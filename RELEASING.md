# Versions and releases

Each language package is versioned and released independently so fixes in one implementation do not block another.

| Object | Identifier | Identifies |
|---|---|---|
| C++20 library | SemVer, tag `cpp/v0.2.0` (or repo tag `v0.2.0` while C++ is the sole release) | C++ headers, CMake targets, and fixes in `cpp/` |
| Rust crate (planned) | SemVer, tag `rust/v0.1.0` | Rust API, implementation, and fixes in `rust/dct8/` |
| Repository | Full Git commit | All implementations, tests, conformance docs, and benchmarks together |

- Bump only the packages whose shipped contents change. Changes to documentation or benchmarks alone do not trigger a library release.
- Track cross-language bugs per language; do not mark an issue fixed in an implementation that has not been validated.

## Compatibility

| Change | From 1.0 | During 0.x |
|---|---|---|
| Bug fix, or internal change keeping all public contracts | Patch | Patch |
| New public API or capability | Minor | Minor |
| Removed API or incompatible behavior | Major | Minor, with migration notes |

Public contracts are defined in [`conformance/semantics.md`](conformance/semantics.md): virtual-cage isolation and LIFO rewind for `lexical_arena`, plain-struct pointer reachability, generational write-watch soundness, destructor execution, unmanaged thread pause isolation, and header-level compatibility guarantees. The size of a performance change never determines the SemVer increment.

## Release checklist

1. Confirm all CI lanes (`governance`, `test` on macOS ARM64 and Linux x86_64) are green at the release commit. Performance is accepted per pull request via paired benchmarks ([benchmarking](docs/development/benchmarking.md)).
2. Verify version numbers in `CMakeLists.txt` and `cpp/CMakeLists.txt` match the release tag, and confirm the capability table in [`README.md`](README.md#status-by-language) is current.
3. Write release notes from pull requests merged since the previous tag, grouped into breaking changes with migration notes, additions, fixes, and measured performance changes citing their benchmark evidence. Omit internal `ci`, `docs`, `refactor`, `test`, and `chore` changes unless user-visible.
4. Create an annotated tag with the release notes (`git tag -a v0.2.0 --cleanup=whitespace -F notes.md`) and verify a clean `cmake -B build` + `ctest` + consumer `FetchContent` build from the tagged commit.
5. Push the validated tag. Never move or overwrite a published tag; ship fixes in the next patch version.
