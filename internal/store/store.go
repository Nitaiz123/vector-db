// Package store implements the vector database collection store.
//
// A Collection is a named group of vectors with:
//   - A shared dimensionality
//   - A distance metric (cosine, euclidean, dot product)
//   - An HNSW index for ANN search
//   - A metadata store (JSON payloads per vector)
//   - Persistent WAL (write-ahead log) for durability
package store

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Nitaiz123/vector-db/internal/hnsw"
)

// DistanceMetric identifies the distance function for a collection.
type DistanceMetric string

const (
	MetricCosine     DistanceMetric = "cosine"
	MetricEuclidean  DistanceMetric = "euclidean"
	MetricDotProduct DistanceMetric = "dot_product"
)

// CollectionConfig defines a collection's configuration.
type CollectionConfig struct {
	Name           string         `json:"name"`
	Dimension      int            `json:"dimension"`
	Metric         DistanceMetric `json:"metric"`
	M              int            `json:"m"`               // HNSW M parameter
	EfConstruction int            `json:"ef_construction"` // HNSW ef_construction
	EfSearch       int            `json:"ef_search"`       // HNSW ef_search
}

// Vector is a stored vector with metadata.
type Vector struct {
	ID        uint64                 `json:"id"`
	Values    []float32              `json:"values"`
	Metadata  map[string]interface{} `json:"metadata,omitempty"`
	CreatedAt time.Time              `json:"created_at"`
}

// SearchResult is a nearest neighbor result.
type SearchResult struct {
	ID       uint64                 `json:"id"`
	Distance float32                `json:"distance"`
	Score    float32                `json:"score"` // 1 - distance for cosine
	Metadata map[string]interface{} `json:"metadata,omitempty"`
	Values   []float32              `json:"values,omitempty"`
}

// Collection is a named vector collection.
type Collection struct {
	mu       sync.RWMutex
	cfg      CollectionConfig
	index    *hnsw.HNSW
	vectors  map[uint64]*Vector
	nextID   atomic.Uint64
	walFile  *os.File
	dataDir  string
}

// newCollection creates a new collection.
func newCollection(cfg CollectionConfig, dataDir string) (*Collection, error) {
	if cfg.M == 0 {
		cfg.M = 16
	}
	if cfg.EfConstruction == 0 {
		cfg.EfConstruction = 200
	}
	if cfg.EfSearch == 0 {
		cfg.EfSearch = 50
	}
	if cfg.Metric == "" {
		cfg.Metric = MetricCosine
	}

	hnswCfg := hnsw.Config{
		M:              cfg.M,
		EfConstruction: cfg.EfConstruction,
		EfSearch:       cfg.EfSearch,
		Distance:       metricToFunc(cfg.Metric),
	}
	hnswCfg.Ml = 1.0 / float64(cfg.M)

	c := &Collection{
		cfg:     cfg,
		index:   hnsw.New(cfg.Dimension, hnswCfg),
		vectors: make(map[uint64]*Vector),
		dataDir: dataDir,
	}
	c.nextID.Store(1)

	// Open WAL file if dataDir is set
	if dataDir != "" {
		if err := os.MkdirAll(filepath.Join(dataDir, cfg.Name), 0755); err != nil {
			return nil, err
		}
		walPath := filepath.Join(dataDir, cfg.Name, "wal.jsonl")
		f, err := os.OpenFile(walPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
		if err != nil {
			return nil, err
		}
		c.walFile = f
	}

	return c, nil
}

// Insert adds a vector to the collection.
func (c *Collection) Insert(values []float32, metadata map[string]interface{}) (*Vector, error) {
	if len(values) != c.cfg.Dimension {
		return nil, fmt.Errorf("dimension mismatch: expected %d, got %d", c.cfg.Dimension, len(values))
	}

	id := c.nextID.Add(1) - 1
	v := &Vector{
		ID:        id,
		Values:    values,
		Metadata:  metadata,
		CreatedAt: time.Now(),
	}

	c.mu.Lock()
	c.vectors[id] = v
	c.mu.Unlock()

	c.index.Insert(id, values)

	// Write to WAL
	c.writeWAL("insert", v)

	return v, nil
}

// Get retrieves a vector by ID.
func (c *Collection) Get(id uint64) (*Vector, error) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	v, ok := c.vectors[id]
	if !ok {
		return nil, fmt.Errorf("vector %d not found", id)
	}
	return v, nil
}

// Delete removes a vector from the collection.
func (c *Collection) Delete(id uint64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, ok := c.vectors[id]; !ok {
		return fmt.Errorf("vector %d not found", id)
	}
	delete(c.vectors, id)
	c.index.Delete(id)
	c.writeWAL("delete", map[string]uint64{"id": id})
	return nil
}

// Search finds the k nearest neighbors to the query vector.
func (c *Collection) Search(query []float32, k int, filter map[string]interface{}, includeValues bool) ([]SearchResult, error) {
	if len(query) != c.cfg.Dimension {
		return nil, fmt.Errorf("dimension mismatch: expected %d, got %d", c.cfg.Dimension, len(query))
	}

	// Get more candidates if filtering
	ef := k
	if filter != nil {
		ef = k * 10
	}
	if ef < c.cfg.EfSearch {
		ef = c.cfg.EfSearch
	}

	raw := c.index.Search(query, ef)

	c.mu.RLock()
	defer c.mu.RUnlock()

	results := make([]SearchResult, 0, k)
	for _, r := range raw {
		v, ok := c.vectors[r.ID]
		if !ok {
			continue
		}

		// Apply metadata filter
		if filter != nil && !matchesFilter(v.Metadata, filter) {
			continue
		}

		sr := SearchResult{
			ID:       r.ID,
			Distance: r.Distance,
			Score:    1.0 - r.Distance,
			Metadata: v.Metadata,
		}
		if includeValues {
			sr.Values = v.Values
		}
		results = append(results, sr)
		if len(results) >= k {
			break
		}
	}
	return results, nil
}

// Count returns the number of vectors in the collection.
func (c *Collection) Count() int {
	return c.index.Size()
}

// Config returns the collection configuration.
func (c *Collection) Config() CollectionConfig {
	return c.cfg
}

// Close closes the collection and flushes the WAL.
func (c *Collection) Close() error {
	if c.walFile != nil {
		return c.walFile.Close()
	}
	return nil
}

func (c *Collection) writeWAL(op string, data interface{}) {
	if c.walFile == nil {
		return
	}
	entry := map[string]interface{}{
		"op":        op,
		"timestamp": time.Now().UnixNano(),
		"data":      data,
	}
	line, _ := json.Marshal(entry)
	c.walFile.Write(append(line, '\n'))
}

// matchesFilter checks if metadata matches a filter map.
func matchesFilter(metadata, filter map[string]interface{}) bool {
	for k, v := range filter {
		mv, ok := metadata[k]
		if !ok {
			return false
		}
		// Simple equality check
		if fmt.Sprintf("%v", mv) != fmt.Sprintf("%v", v) {
			return false
		}
	}
	return true
}

func metricToFunc(m DistanceMetric) hnsw.DistanceFunc {
	switch m {
	case MetricEuclidean:
		return hnsw.EuclideanDistance
	case MetricDotProduct:
		return hnsw.DotProductDistance
	default:
		return hnsw.CosineDistance
	}
}

// ---- Database ----

// DB is the top-level vector database, managing multiple collections.
type DB struct {
	mu          sync.RWMutex
	collections map[string]*Collection
	dataDir     string
}

// NewDB creates a new vector database.
func NewDB(dataDir string) *DB {
	return &DB{
		collections: make(map[string]*Collection),
		dataDir:     dataDir,
	}
}

// CreateCollection creates a new collection.
func (db *DB) CreateCollection(cfg CollectionConfig) (*Collection, error) {
	db.mu.Lock()
	defer db.mu.Unlock()

	if _, ok := db.collections[cfg.Name]; ok {
		return nil, fmt.Errorf("collection %q already exists", cfg.Name)
	}
	if cfg.Dimension <= 0 {
		return nil, fmt.Errorf("dimension must be positive")
	}

	c, err := newCollection(cfg, db.dataDir)
	if err != nil {
		return nil, err
	}
	db.collections[cfg.Name] = c
	return c, nil
}

// GetCollection retrieves a collection by name.
func (db *DB) GetCollection(name string) (*Collection, error) {
	db.mu.RLock()
	defer db.mu.RUnlock()
	c, ok := db.collections[name]
	if !ok {
		return nil, fmt.Errorf("collection %q not found", name)
	}
	return c, nil
}

// DeleteCollection removes a collection.
func (db *DB) DeleteCollection(name string) error {
	db.mu.Lock()
	defer db.mu.Unlock()
	c, ok := db.collections[name]
	if !ok {
		return fmt.Errorf("collection %q not found", name)
	}
	c.Close()
	delete(db.collections, name)
	return nil
}

// ListCollections returns all collection names and configs.
func (db *DB) ListCollections() []CollectionConfig {
	db.mu.RLock()
	defer db.mu.RUnlock()
	result := make([]CollectionConfig, 0, len(db.collections))
	for _, c := range db.collections {
		result = append(result, c.Config())
	}
	return result
}

// Close closes all collections.
func (db *DB) Close() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	for _, c := range db.collections {
		c.Close()
	}
	return nil
}
