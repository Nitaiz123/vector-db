// Package hnsw implements the Hierarchical Navigable Small World (HNSW) algorithm
// for approximate nearest neighbor (ANN) search.
//
// HNSW builds a multi-layer graph where:
//   - Layer 0 contains all nodes with dense connections
//   - Higher layers contain exponentially fewer nodes (skip-list-like)
//   - Each node has M bidirectional connections per layer
//
// Search complexity: O(log N) average
// Insert complexity: O(log N) average
// Memory: O(N * M * layers)
//
// References:
//   - Malkov & Yashunin (2018): "Efficient and robust approximate nearest neighbor
//     search using Hierarchical Navigable Small World graphs"
//     https://arxiv.org/abs/1603.09320
package hnsw

import (
	"container/heap"
	"math"
	"math/rand"
	"sync"
)

// DistanceFunc computes the distance between two vectors.
type DistanceFunc func(a, b []float32) float32

// ---- Distance Functions ----

// CosineDistance returns 1 - cosine_similarity(a, b).
func CosineDistance(a, b []float32) float32 {
	var dot, normA, normB float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		normA += float64(a[i]) * float64(a[i])
		normB += float64(b[i]) * float64(b[i])
	}
	if normA == 0 || normB == 0 {
		return 1.0
	}
	return float32(1.0 - dot/(math.Sqrt(normA)*math.Sqrt(normB)))
}

// EuclideanDistance returns the L2 distance between a and b.
func EuclideanDistance(a, b []float32) float32 {
	var sum float64
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		sum += d * d
	}
	return float32(math.Sqrt(sum))
}

// DotProductDistance returns 1 - dot_product(a, b) (for normalized vectors).
func DotProductDistance(a, b []float32) float32 {
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return float32(1.0 - dot)
}

// ---- Priority Queue ----

// Item is an element in the priority queue.
type Item struct {
	id       uint64
	distance float32
	index    int
}

// MinHeap is a min-heap of Items (smallest distance first).
type MinHeap []Item

func (h MinHeap) Len() int            { return len(h) }
func (h MinHeap) Less(i, j int) bool  { return h[i].distance < h[j].distance }
func (h MinHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i]; h[i].index = i; h[j].index = j }
func (h *MinHeap) Push(x interface{}) { item := x.(Item); item.index = len(*h); *h = append(*h, item) }
func (h *MinHeap) Pop() interface{}   { old := *h; n := len(old); item := old[n-1]; *h = old[:n-1]; return item }

// MaxHeap is a max-heap of Items (largest distance first).
type MaxHeap []Item

func (h MaxHeap) Len() int            { return len(h) }
func (h MaxHeap) Less(i, j int) bool  { return h[i].distance > h[j].distance }
func (h MaxHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *MaxHeap) Push(x interface{}) { *h = append(*h, x.(Item)) }
func (h *MaxHeap) Pop() interface{}   { old := *h; n := len(old); item := old[n-1]; *h = old[:n-1]; return item }

// ---- HNSW Node ----

// node is a vertex in the HNSW graph.
type node struct {
	id       uint64
	vector   []float32
	mu       sync.RWMutex
	friends  [][]uint64 // friends[layer] = list of neighbor IDs
}

func newNode(id uint64, vector []float32, maxLayer int) *node {
	n := &node{
		id:      id,
		vector:  vector,
		friends: make([][]uint64, maxLayer+1),
	}
	for i := range n.friends {
		n.friends[i] = make([]uint64, 0, 16)
	}
	return n
}

func (n *node) addFriend(layer int, friendID uint64) {
	n.friends[layer] = append(n.friends[layer], friendID)
}

func (n *node) getFriends(layer int) []uint64 {
	if layer >= len(n.friends) {
		return nil
	}
	return n.friends[layer]
}

// ---- HNSW Index ----

// Config holds HNSW hyperparameters.
type Config struct {
	M              int     // max connections per node per layer (default: 16)
	EfConstruction int     // size of dynamic candidate list during construction (default: 200)
	EfSearch       int     // size of dynamic candidate list during search (default: 50)
	Ml             float64 // level multiplier: 1/ln(M) (default: 1/ln(16))
	Distance       DistanceFunc
}

// DefaultConfig returns HNSW defaults (tuned for good recall/speed tradeoff).
func DefaultConfig() Config {
	m := 16
	return Config{
		M:              m,
		EfConstruction: 200,
		EfSearch:       50,
		Ml:             1.0 / math.Log(float64(m)),
		Distance:       CosineDistance,
	}
}

// HNSW is the Hierarchical Navigable Small World index.
type HNSW struct {
	mu       sync.RWMutex
	nodes    map[uint64]*node
	entryID  uint64
	entryLevel int
	maxLevel int
	cfg      Config
	rng      *rand.Rand
	dim      int
	size     int
}

// New creates a new HNSW index.
func New(dim int, cfg Config) *HNSW {
	if cfg.Distance == nil {
		cfg.Distance = CosineDistance
	}
	return &HNSW{
		nodes:    make(map[uint64]*node),
		cfg:      cfg,
		rng:      rand.New(rand.NewSource(42)),
		dim:      dim,
		maxLevel: 0,
	}
}

// Insert adds a vector to the index.
func (h *HNSW) Insert(id uint64, vector []float32) {
	h.mu.Lock()
	defer h.mu.Unlock()

	// Determine the level for this node
	level := h.randomLevel()

	n := newNode(id, vector, level)
	h.nodes[id] = n
	h.size++

	// First node becomes the entry point
	if h.size == 1 {
		h.entryID = id
		h.entryLevel = level
		h.maxLevel = level
		return
	}

	entryID := h.entryID
	entryLevel := h.entryLevel

	// Phase 1: Traverse from top layer down to level+1 (greedy search, ef=1)
	for lc := entryLevel; lc > level; lc-- {
		candidates := h.searchLayer(vector, entryID, 1, lc)
		if len(candidates) > 0 {
			entryID = candidates[0].id
		}
	}

	// Phase 2: Insert into layers 0..level
	for lc := min(level, entryLevel); lc >= 0; lc-- {
		// Find ef_construction nearest neighbors in this layer
		candidates := h.searchLayer(vector, entryID, h.cfg.EfConstruction, lc)

		// Select M best neighbors
		neighbors := h.selectNeighbors(vector, candidates, h.cfg.M)

		// Add bidirectional connections
		n.friends[lc] = make([]uint64, 0, len(neighbors))
		for _, nb := range neighbors {
			n.friends[lc] = append(n.friends[lc], nb.id)
			nbNode := h.nodes[nb.id]
			nbNode.mu.Lock()
			nbNode.friends[lc] = append(nbNode.friends[lc], id)
			// Prune if over capacity
			if len(nbNode.friends[lc]) > h.cfg.M*2 {
				nbNode.friends[lc] = h.pruneConnections(nbNode.vector, nbNode.friends[lc], h.cfg.M)
			}
			nbNode.mu.Unlock()
		}

		if len(candidates) > 0 {
			entryID = candidates[0].id
		}
	}

	// Update entry point if this node has a higher level
	if level > h.maxLevel {
		h.maxLevel = level
		h.entryLevel = level
		h.entryID = id
	}
}

// Search returns the k nearest neighbors to the query vector.
func (h *HNSW) Search(query []float32, k int) []SearchResult {
	h.mu.RLock()
	defer h.mu.RUnlock()

	if h.size == 0 {
		return nil
	}

	entryID := h.entryID
	entryLevel := h.entryLevel

	// Phase 1: Greedy descent from top layer to layer 1
	for lc := entryLevel; lc > 0; lc-- {
		candidates := h.searchLayer(query, entryID, 1, lc)
		if len(candidates) > 0 {
			entryID = candidates[0].id
		}
	}

	// Phase 2: Search layer 0 with ef_search candidates
	ef := h.cfg.EfSearch
	if ef < k {
		ef = k
	}
	candidates := h.searchLayer(query, entryID, ef, 0)

	// Return top-k
	result := make([]SearchResult, 0, k)
	for i, c := range candidates {
		if i >= k {
			break
		}
		result = append(result, SearchResult{
			ID:       c.id,
			Distance: c.distance,
		})
	}
	return result
}

// Delete removes a node from the index (tombstone — does not relink).
func (h *HNSW) Delete(id uint64) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.nodes[id]; !ok {
		return false
	}
	delete(h.nodes, id)
	h.size--
	return true
}

// Size returns the number of vectors in the index.
func (h *HNSW) Size() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.size
}

// ---- Internal Methods ----

// searchLayer performs a greedy beam search in a single layer.
func (h *HNSW) searchLayer(query []float32, entryID uint64, ef int, layer int) []Item {
	entryNode, ok := h.nodes[entryID]
	if !ok {
		return nil
	}

	entryDist := h.cfg.Distance(query, entryNode.vector)

	// visited set
	visited := make(map[uint64]bool)
	visited[entryID] = true

	// candidates: min-heap (closest first)
	candidates := &MinHeap{{id: entryID, distance: entryDist}}
	heap.Init(candidates)

	// results: max-heap (farthest first, bounded to ef)
	results := &MaxHeap{{id: entryID, distance: entryDist}}
	heap.Init(results)

	for candidates.Len() > 0 {
		// Pop closest candidate
		c := heap.Pop(candidates).(Item)

		// If closest candidate is farther than worst result, stop
		if results.Len() >= ef && c.distance > (*results)[0].distance {
			break
		}

		// Explore neighbors
		cNode, ok := h.nodes[c.id]
		if !ok {
			continue
		}
		cNode.mu.RLock()
		friends := make([]uint64, len(cNode.getFriends(layer)))
		copy(friends, cNode.getFriends(layer))
		cNode.mu.RUnlock()

		for _, friendID := range friends {
			if visited[friendID] {
				continue
			}
			visited[friendID] = true

			friendNode, ok := h.nodes[friendID]
			if !ok {
				continue
			}
			dist := h.cfg.Distance(query, friendNode.vector)

			if results.Len() < ef || dist < (*results)[0].distance {
				heap.Push(candidates, Item{id: friendID, distance: dist})
				heap.Push(results, Item{id: friendID, distance: dist})
				if results.Len() > ef {
					heap.Pop(results)
				}
			}
		}
	}

	// Convert results to sorted slice (closest first)
	sorted := make([]Item, results.Len())
	for i := len(sorted) - 1; i >= 0; i-- {
		sorted[i] = heap.Pop(results).(Item)
	}
	return sorted
}

// selectNeighbors selects the best M neighbors using the simple heuristic.
func (h *HNSW) selectNeighbors(query []float32, candidates []Item, m int) []Item {
	if len(candidates) <= m {
		return candidates
	}
	return candidates[:m]
}

// pruneConnections reduces connections to at most m using distance-based pruning.
func (h *HNSW) pruneConnections(vector []float32, friends []uint64, m int) []uint64 {
	if len(friends) <= m {
		return friends
	}
	items := make([]Item, 0, len(friends))
	for _, fid := range friends {
		fn, ok := h.nodes[fid]
		if !ok {
			continue
		}
		items = append(items, Item{id: fid, distance: h.cfg.Distance(vector, fn.vector)})
	}
	// Sort by distance
	mh := MinHeap(items)
	heap.Init(&mh)
	result := make([]uint64, 0, m)
	for len(result) < m && mh.Len() > 0 {
		item := heap.Pop(&mh).(Item)
		result = append(result, item.id)
	}
	return result
}

// randomLevel returns a random level for a new node.
// Level distribution: P(level >= l) = (1/M)^l
func (h *HNSW) randomLevel() int {
	level := 0
	for h.rng.Float64() < (1.0/float64(h.cfg.M)) && level < 16 {
		level++
	}
	return level
}

// SearchResult is a single nearest neighbor result.
type SearchResult struct {
	ID       uint64
	Distance float32
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
