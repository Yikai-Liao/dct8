// ============================================================================
// bench_go.go — Algorithmically Identical 7-Scenario Benchmark in Go 1.27.1
// Evaluated under:
//   1. Default Go 1.27.1 (`Green Tea GC` enabled by default)
//   2. `GOEXPERIMENT=nogreenteagc` (Legacy Tricolor Mark-Sweep GC)
// ============================================================================
package main

import (
	"fmt"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

type TreeNode struct {
	item  int64
	left  *TreeNode
	right *TreeNode
}

type MsgPacket struct {
	seq     int64
	payload int64
	sub     *MsgPacket
	tag     int64
}

type CycleNode struct {
	val  int64
	prev *CycleNode
	next *CycleNode
	slot int64
}

type TermNode struct {
	termID int64
	next   *TermNode
	tf     int64
}

type Embedding128 struct {
	v [32]float32
}

type DocHeader struct {
	docID int64
	terms *TermNode
	emb   *Embedding128
	flags int64
}

type DagNode struct {
	opHash int64
	in0    *DagNode
	in1    *DagNode
	equiv  *DagNode
}

type RaiiHandle struct {
	id    int64
	child *TreeNode
	pad   int64
}

var globalSink atomic.Int64

func buildTree(depth int, item int64) *TreeNode {
	if depth == 0 {
		return &TreeNode{item: item}
	}
	l := buildTree(depth-1, item*2-1)
	r := buildTree(depth-1, item*2)
	return &TreeNode{item: item, left: l, right: r}
}

func checkTree(n *TreeNode) int64 {
	if n.left == nil {
		return n.item
	}
	return n.item + checkTree(n.left) - checkTree(n.right)
}

func gcStatsSnapshot() (uint32, uint64, [256]uint64) {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	return ms.NumGC, ms.PauseTotalNs, ms.PauseNs
}

func printRow(wl, eng string, totalObjs uint64, dur time.Duration, gc0, gc1 uint32, pt0, pt1 uint64, pauses [256]uint64) {
	sec := dur.Seconds()
	mops := (float64(totalObjs) / 1e6) / sec
	gcs := gc1 - gc0
	avgUs := 0.0
	maxUs := 0.0
	if gcs > 0 {
		avgUs = float64(pt1-pt0) / 1000.0 / float64(gcs)
		limit := min(int(gcs), 256)
		for i := 0; i < limit; i++ {
			idx := (gc1 - uint32(i)) % 256
			u := float64(pauses[idx]) / 1000.0
			if u > maxUs {
				maxUs = u
			}
		}
	}
	fmt.Printf("  %-18s | %-22s | %7.3f s | %8.2f M objs/s | GCs: %4d | Pause avg/max: %6.1f / %6.1f us\n",
		wl, eng, sec, mops, gcs, avgUs, maxUs)
}

func runW1(eng string) {
	const threads = 8
	const reqsPerThread = 500
	const depth = 11
	const nodesPerTree = (1 << (depth + 1)) - 1
	const totalObjs = uint64(threads * reqsPerThread * nodesPerTree)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			var acc int64
			for r := 0; r < reqsPerThread; r++ {
				root := buildTree(depth, int64(r+tid))
				acc += checkTree(root)
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W1_Ephemeral_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW2(numThreads int, label, eng string) {
	const residentDepth = 15
	const churnDepth = 10
	treesPerThread := 2048
	if numThreads == 1 {
		treesPerThread = 4096
	}
	residentObjs := uint64((1 << (residentDepth + 1)) - 1)
	totalObjs := residentObjs + uint64(numThreads*treesPerThread*((1<<(churnDepth+1))-1))

	runtime.GC()
	runtime.GOMAXPROCS(numThreads)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	longLived := buildTree(residentDepth, 42)
	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < numThreads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			var acc int64
			for i := 0; i < treesPerThread; i++ {
				tmp := buildTree(churnDepth, int64(i+tid))
				acc += checkTree(tmp)
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	globalSink.Add(sum.Load() + checkTree(longLived))
	runtime.KeepAlive(longLived)
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	runtime.GOMAXPROCS(8)
	printRow(label, eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW3(eng string) {
	const pairs = 4
	const msgsPerPair = 2_000_000
	const batchSize = 64
	const totalObjs = uint64(pairs * msgsPerPair * 2)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for p := 0; p < pairs; p++ {
		ch := make(chan []*MsgPacket, 64)
		wg.Add(2)
		go func(pid int) {
			defer wg.Done()
			batch := make([]*MsgPacket, 0, batchSize)
			for i := 0; i < msgsPerPair; i++ {
				sub := &MsgPacket{seq: int64(i), payload: 1, tag: int64(pid)}
				pkt := &MsgPacket{seq: int64(i), payload: 2, sub: sub, tag: int64(pid)}
				batch = append(batch, pkt)
				if len(batch) == batchSize {
					ch <- batch
					batch = make([]*MsgPacket, 0, batchSize)
				}
			}
			if len(batch) > 0 {
				ch <- batch
			}
			close(ch)
		}(p)

		go func() {
			defer wg.Done()
			var acc int64
			for batch := range ch {
				for _, pkt := range batch {
					acc += pkt.payload + pkt.sub.payload
				}
			}
			sum.Add(acc)
		}()
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W3_CrossThread_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW4(eng string) {
	const threads = 8
	const window = 16384
	const stepsPerThread = 1_000_000
	const totalObjs = uint64(threads * stepsPerThread * 2)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			win := make([]*CycleNode, window)
			for i := 0; i < stepsPerThread; i++ {
				a := &CycleNode{val: int64(i), slot: int64(tid)}
				b := &CycleNode{val: int64(i + 1), prev: a, slot: int64(tid)}
				a.next = b
				win[i&(window-1)] = a
			}
			var acc int64
			for _, p := range win {
				if p != nil {
					acc += p.val + p.next.val
				}
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W4_CyclicCache_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW5(eng string) {
	const threads = 8
	const docsPerThread = 400_000
	const window = 2048
	const totalObjs = uint64(threads * docsPerThread * 4)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			win := make([]*DocHeader, window)
			for i := 0; i < docsPerThread; i++ {
				t1 := &TermNode{termID: int64(i), tf: 1}
				t2 := &TermNode{termID: int64(i + 1), next: t1, tf: 2}
				emb := &Embedding128{}
				emb.v[0] = float32(i & 255)
				doc := &DocHeader{docID: int64(i), terms: t2, emb: emb, flags: int64(tid)}
				win[i&(window-1)] = doc
			}
			var acc int64
			for _, d := range win {
				if d != nil {
					acc += d.terms.tf + int64(d.emb.v[0])
				}
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W5_HeteroNOSCAN_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW6(eng string) {
	const threads = 8
	const iters = 1_500_000
	const totalObjs = uint64(threads * iters)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	var cleanupCount atomic.Int64
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			var acc int64
			last := &TreeNode{item: int64(tid)}
			for i := 0; i < iters; i++ {
				if i%10 == 0 {
					h := &RaiiHandle{id: int64(i), child: last}
					runtime.AddCleanup(h, func(c *atomic.Int64) {
						c.Add(1)
					}, &cleanupCount)
					acc += h.id
				} else {
					last = &TreeNode{item: int64(i), left: last.left}
					acc += last.item
				}
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W6_RAII_Mix_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}


func evalDagRoots(roots [8]*DagNode) int64 {
	var acc int64
	for r := 0; r < 8; r++ {
		cur := roots[r]
		for step := 0; step < 24 && cur != nil; step++ {
			acc ^= cur.opHash + int64(step)
			if (step&3) == 0 && cur.equiv != nil {
				cur = cur.equiv
			} else if (step & 1) != 0 {
				cur = cur.in1
			} else {
				cur = cur.in0
			}
		}
	}
	return acc
}

func runW8(eng string) {
	const threads = 8
	const passesPerThread = 600
	const nodesPerPass = 8192
	const totalObjs = uint64(threads * passesPerThread * nodesPerPass)

	runtime.GC()
	runtime.GOMAXPROCS(8)
	gc0, pt0, _ := gcStatsSnapshot()
	t0 := time.Now()

	var wg sync.WaitGroup
	var sum atomic.Int64
	for t := 0; t < threads; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			var ssa [512]*DagNode
			var acc int64
			for p := 0; p < passesPerThread; p++ {
				var prev *DagNode
				for i := 0; i < nodesPerPass; i++ {
					p0 := prev
					p1 := prev
					if i >= 16 {
						mask := uint32(511)
						if i < 512 {
							mask = 15
						}
						p1 = ssa[((uint32(i)*2654435761)>>23)&mask]
					}
					n := &DagNode{opHash: int64(i ^ p ^ tid), in0: p0, in1: p1}
					if i >= 16 && (i&3) == 3 {
						mask := uint32(511)
						if i < 512 {
							mask = 15
						}
						a := ssa[((uint32(i)*2246822519)>>23)&mask]
						b := ssa[(i-2)&511]
						a.equiv = b
						b.equiv = n
						n.equiv = a
					}
					ssa[i&511] = n
					prev = n
				}
				var roots [8]*DagNode
				for r := 0; r < 8; r++ {
					roots[r] = ssa[(nodesPerPass-1-r)&511]
				}
				acc += evalDagRoots(roots)
			}
			sum.Add(acc)
		}(t)
	}
	wg.Wait()
	dur := time.Since(t0)
	gc1, pt1, pauses := gcStatsSnapshot()
	globalSink.Add(sum.Load())
	printRow("W8_ComplexDAG_8T", eng, totalObjs, dur, gc0, gc1, pt0, pt1, pauses)
}

func runW7(eng string) {
	runtime.GC()
	runtime.GOMAXPROCS(8)
	debug.SetGCPercent(100)

	var stop atomic.Bool
	samples := make([][]uint64, 2)
	var rtWg sync.WaitGroup

	for r := 0; r < 2; r++ {
		rtWg.Add(1)
		go func(rid int) {
			defer rtWg.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			local := make([]uint64, 0, 250_000)
			state := 1.0 + float64(rid)
			for !stop.Load() {
				t0 := time.Now()
				for k := 0; k < 2000; k++ {
					state = state*0.999999 + 0.000001*float64(k)
				}
				dt := uint64(time.Since(t0).Nanoseconds())
				local = append(local, dt)
			}
			globalSink.Add(int64(state))
			samples[rid] = local
		}(r)
	}

	gc0, pt0, _ := gcStatsSnapshot()
	var wg sync.WaitGroup
	for t := 0; t < 6; t++ {
		wg.Add(1)
		go func(tid int) {
			defer wg.Done()
			win := make([]*CycleNode, 8192)
			for i := 0; i < 600_000; i++ {
				a := &CycleNode{val: int64(i), slot: int64(tid)}
				b := &CycleNode{val: int64(i + 1), prev: a, slot: int64(tid)}
				a.next = b
				win[i&8191] = a
			}
		}(t)
	}
	wg.Wait()
	stop.Store(true)
	rtWg.Wait()
	gc1, pt1, _ := gcStatsSnapshot()

	all := append(samples[0], samples[1]...)
	slices.Sort(all)
	pct := func(p float64) float64 {
		if len(all) == 0 {
			return 0
		}
		idx := int(p * float64(len(all)-1))
		return float64(all[idx]) / 1000.0
	}
	gcs := gc1 - gc0
	avgPause := 0.0
	if gcs > 0 {
		avgPause = float64(pt1-pt0) / 1000.0 / float64(gcs)
	}
	fmt.Printf("\n=== [W7] Go (%s) Co-Located Real-Time Goroutine Jitter (6 GC Workers + 2 LockOSThread RT Goroutines) ===\n", eng)
	fmt.Printf("  Go GC Cycles Triggered During RT Window : %d (Avg STW Pause Reported: %.1f us)\n", gcs, avgPause)
	fmt.Printf("  RT Goroutine Tick Latency (%d ticks) -> P50: %.2f us | P99: %.2f us | P99.9: %.2f us | P99.99: %.2f us | Max: %.2f us\n",
		len(all), pct(0.50), pct(0.99), pct(0.999), pct(0.9999), pct(1.0))
}

func main() {
	eng := "Go 1.27 GreenTeaGC"
	if len(os.Args) > 1 {
		eng = os.Args[1]
	}
	fmt.Printf("====================================================================================================\n")
	fmt.Printf("  %s (%s/%s) Benchmark Suite\n", eng, runtime.GOOS, runtime.GOARCH)
	fmt.Printf("====================================================================================================\n")

	runW1(eng)
	runW2(1, "W2a_BinTrees_1T", eng)
	runW2(8, "W2b_BinTrees_8T", eng)
	runW3(eng)
	runW4(eng)
	runW5(eng)
	runW6(eng)
	runW8(eng)
	runW7(eng)
	fmt.Printf("\n(anti-DCE checksum sink = %d)\n", globalSink.Load())
}
