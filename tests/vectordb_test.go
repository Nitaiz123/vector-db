package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/Nitaiz123/vector-db/internal/api"
	"github.com/Nitaiz123/vector-db/internal/hnsw"
	"github.com/Nitaiz123/vector-db/internal/store"
)

// ---- Distance Function Tests ----

func TestCosineDistance(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{0, 1, 0}
	d := hnsw.CosineDistance(a, b)
	if math.Abs(float64(d)-1.0) > 1e-6 {
		t.Errorf("orthogonal vectors: expected distance 1.0, got %f", d)
	}

	// Identical vectors
	c := []float32{1, 2, 3}
	d2 := hnsw.CosineDistance(c, c)
	if math.Abs(float64(d2)) > 1e-6 {
		t.Errorf("identical vectors: expected distance 0, got %f", d2)
	}
}

func TestEuclideanDistance(t *testing.T) {
	a := []float32{0, 0, 0}
	b := []float32{3, 4, 0}
	d := hnsw.EuclideanDistance(a, b)
	if math.Abs(float64(d)-5.0) > 1e-5 {
		t.Errorf("expected distance 5.0, got %f", d)
	}
}

func TestDotProductDistance(t *testing.T) {
	a := []float32{1, 0, 0}
	b := []float32{1, 0, 0}
	d := hnsw.DotProductDistance(a, b)
	if math.Abs(float64(d)) > 1e-6 {
		t.Errorf("same unit vector: expected distance 0, got %f", d)
	}
}

// ---- HNSW Index Tests ----

func TestHNSWInsertAndSearch(t *testing.T) {
	cfg := hnsw.DefaultConfig()
	cfg.EfSearch = 20
	idx := hnsw.New(3, cfg)

	// Insert 100 random 3D vectors
	rng := rand.New(rand.NewSource(42))
	vectors := make([][]float32, 100)
	for i := range vectors {
		v := []float32{rng.Float32(), rng.Float32(), rng.Float32()}
		vectors[i] = v
		idx.Insert(uint64(i), v)
	}

	if idx.Size() != 100 {
		t.Errorf("expected 100 vectors, got %d", idx.Size())
	}

	// Search for nearest neighbor of vectors[0]
	results := idx.Search(vectors[0], 5)
	if len(results) == 0 {
		t.Fatal("expected search results")
	}
	// The nearest neighbor of vectors[0] should be itself (distance 0)
	if results[0].ID != 0 {
		t.Logf("nearest neighbor of vector[0] is %d (distance %f), expected 0", results[0].ID, results[0].Distance)
	}
	if results[0].Distance > 0.01 {
		t.Errorf("nearest neighbor distance too high: %f", results[0].Distance)
	}
}

func TestHNSWRecall(t *testing.T) {
	// Test recall: HNSW should find the true nearest neighbors with high probability
	dim := 128
	n := 500
	k := 10

	cfg := hnsw.DefaultConfig()
	cfg.M = 16
	cfg.EfConstruction = 200
	cfg.EfSearch = 100
	cfg.Distance = hnsw.EuclideanDistance
	idx := hnsw.New(dim, cfg)

	rng := rand.New(rand.NewSource(123))
	vectors := make([][]float32, n)
	for i := range vectors {
		v := make([]float32, dim)
		for j := range v {
			v[j] = rng.Float32()
		}
		vectors[i] = v
		idx.Insert(uint64(i), v)
	}

	// For 10 random queries, compute brute-force k-NN and compare
	totalRecall := 0.0
	queries := 10
	for q := 0; q < queries; q++ {
		query := make([]float32, dim)
		for j := range query {
			query[j] = rng.Float32()
		}

		// HNSW results
		hnswResults := idx.Search(query, k)
		hnswSet := make(map[uint64]bool)
		for _, r := range hnswResults {
			hnswSet[r.ID] = true
		}

		// Brute-force results
		type dist struct {
			id uint64
			d  float32
		}
		dists := make([]dist, n)
		for i, v := range vectors {
			dists[i] = dist{uint64(i), hnsw.EuclideanDistance(query, v)}
		}
		// Sort by distance (simple selection of top-k)
		trueSet := make(map[uint64]bool)
		for range k {
			minIdx := 0
			for j := 1; j < len(dists); j++ {
				if dists[j].d < dists[minIdx].d {
					minIdx = j
				}
			}
			trueSet[dists[minIdx].id] = true
			dists[minIdx].d = math.MaxFloat32
		}

		// Compute recall
		hits := 0
		for id := range trueSet {
			if hnswSet[id] {
				hits++
			}
		}
		totalRecall += float64(hits) / float64(k)
	}

	avgRecall := totalRecall / float64(queries)
	t.Logf("HNSW recall@%d: %.2f%%", k, avgRecall*100)
	if avgRecall < 0.7 {
		t.Errorf("HNSW recall too low: %.2f%% (expected >= 70%%)", avgRecall*100)
	}
}

func TestHNSWDelete(t *testing.T) {
	cfg := hnsw.DefaultConfig()
	idx := hnsw.New(3, cfg)

	idx.Insert(1, []float32{1, 0, 0})
	idx.Insert(2, []float32{0, 1, 0})
	idx.Insert(3, []float32{0, 0, 1})

	if idx.Size() != 3 {
		t.Errorf("expected 3, got %d", idx.Size())
	}

	deleted := idx.Delete(2)
	if !deleted {
		t.Error("expected delete to return true")
	}
	if idx.Size() != 2 {
		t.Errorf("expected 2 after delete, got %d", idx.Size())
	}

	// Deleting non-existent ID should return false
	if idx.Delete(999) {
		t.Error("expected delete of non-existent ID to return false")
	}
}

func TestHNSWEmptySearch(t *testing.T) {
	cfg := hnsw.DefaultConfig()
	idx := hnsw.New(3, cfg)
	results := idx.Search([]float32{1, 0, 0}, 5)
	if len(results) != 0 {
		t.Errorf("expected empty results for empty index, got %d", len(results))
	}
}

func TestHNSWSingleVector(t *testing.T) {
	cfg := hnsw.DefaultConfig()
	idx := hnsw.New(3, cfg)
	idx.Insert(42, []float32{1, 2, 3})
	results := idx.Search([]float32{1, 2, 3}, 5)
	if len(results) != 1 {
		t.Fatalf("expected 1 result, got %d", len(results))
	}
	if results[0].ID != 42 {
		t.Errorf("expected ID 42, got %d", results[0].ID)
	}
}

// ---- Store Tests ----

func TestCollectionInsertAndGet(t *testing.T) {
	db := store.NewDB("")
	defer db.Close()

	c, err := db.CreateCollection(store.CollectionConfig{
		Name:      "test",
		Dimension: 4,
		Metric:    store.MetricCosine,
	})
	if err != nil {
		t.Fatalf("CreateCollection: %v", err)
	}

	v, err := c.Insert([]float32{1, 0, 0, 0}, map[string]interface{}{"label": "a"})
	if err != nil {
		t.Fatalf("Insert: %v", err)
	}
	if v.ID == 0 {
		t.Error("expected non-zero ID")
	}

	got, err := c.Get(v.ID)
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if got.Values[0] != 1.0 {
		t.Errorf("expected values[0]=1.0, got %f", got.Values[0])
	}
}

func TestCollectionSearch(t *testing.T) {
	db := store.NewDB("")
	defer db.Close()

	c, _ := db.CreateCollection(store.CollectionConfig{
		Name:      "search-test",
		Dimension: 3,
		Metric:    store.MetricCosine,
	})

	c.Insert([]float32{1, 0, 0}, map[string]interface{}{"label": "x-axis"})
	c.Insert([]float32{0, 1, 0}, map[string]interface{}{"label": "y-axis"})
	c.Insert([]float32{0, 0, 1}, map[string]interface{}{"label": "z-axis"})

	results, err := c.Search([]float32{1, 0, 0}, 1, nil, false)
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) == 0 {
		t.Fatal("expected search results")
	}
	if results[0].Metadata["label"] != "x-axis" {
		t.Errorf("expected x-axis as nearest neighbor, got %v", results[0].Metadata["label"])
	}
}

func TestCollectionMetadataFilter(t *testing.T) {
	db := store.NewDB("")
	defer db.Close()

	c, _ := db.CreateCollection(store.CollectionConfig{
		Name:      "filter-test",
		Dimension: 3,
		Metric:    store.MetricCosine,
		EfSearch:  50,
	})

	for i := 0; i < 20; i++ {
		category := "A"
		if i%2 == 0 {
			category = "B"
		}
		c.Insert(
			[]float32{float32(i), 0, 0},
			map[string]interface{}{"category": category},
		)
	}

	// Search with filter
	results, err := c.Search([]float32{1, 0, 0}, 5, map[string]interface{}{"category": "A"}, false)
	if err != nil {
		t.Fatalf("Search with filter: %v", err)
	}
	for _, r := range results {
		if r.Metadata["category"] != "A" {
			t.Errorf("filter failed: got category %v", r.Metadata["category"])
		}
	}
}

func TestCollectionDimensionMismatch(t *testing.T) {
	db := store.NewDB("")
	defer db.Close()

	c, _ := db.CreateCollection(store.CollectionConfig{Name: "dim-test", Dimension: 3})
	_, err := c.Insert([]float32{1, 2}, nil) // wrong dimension
	if err == nil {
		t.Error("expected dimension mismatch error")
	}
}

func TestCollectionDelete(t *testing.T) {
	db := store.NewDB("")
	defer db.Close()

	c, _ := db.CreateCollection(store.CollectionConfig{Name: "del-test", Dimension: 3})
	v, _ := c.Insert([]float32{1, 0, 0}, nil)

	if err := c.Delete(v.ID); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, err := c.Get(v.ID); err == nil {
		t.Error("expected error after delete")
	}
}

// ---- HTTP API Tests ----

func newTestServer(t *testing.T) http.Handler {
	t.Helper()
	db := store.NewDB("")
	t.Cleanup(func() { db.Close() })
	return api.New(db)
}

func TestAPIHealth(t *testing.T) {
	srv := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/health", nil)
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Errorf("expected 200, got %d", w.Code)
	}
}

func TestAPICreateCollection(t *testing.T) {
	srv := newTestServer(t)
	body, _ := json.Marshal(store.CollectionConfig{Name: "embeddings", Dimension: 384, Metric: store.MetricCosine})
	req := httptest.NewRequest(http.MethodPost, "/collections", bytes.NewReader(body))
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Errorf("expected 201, got %d: %s", w.Code, w.Body.String())
	}
}

func TestAPIInsertAndSearch(t *testing.T) {
	srv := newTestServer(t)

	// Create collection
	body, _ := json.Marshal(store.CollectionConfig{Name: "test", Dimension: 3, Metric: store.MetricCosine})
	req := httptest.NewRequest(http.MethodPost, "/collections", bytes.NewReader(body))
	srv.ServeHTTP(httptest.NewRecorder(), req)

	// Insert vectors
	for i := 0; i < 5; i++ {
		vBody, _ := json.Marshal(map[string]interface{}{
			"values":   []float32{float32(i), 0, 0},
			"metadata": map[string]interface{}{"idx": i},
		})
		req := httptest.NewRequest(http.MethodPost, "/collections/test/vectors", bytes.NewReader(vBody))
		w := httptest.NewRecorder()
		srv.ServeHTTP(w, req)
		if w.Code != http.StatusCreated {
			t.Fatalf("insert failed: %d %s", w.Code, w.Body.String())
		}
	}

	// Search
	searchBody, _ := json.Marshal(map[string]interface{}{
		"query": []float32{4, 0, 0},
		"k":     3,
	})
	req2 := httptest.NewRequest(http.MethodPost, "/collections/test/search", bytes.NewReader(searchBody))
	w2 := httptest.NewRecorder()
	srv.ServeHTTP(w2, req2)
	if w2.Code != http.StatusOK {
		t.Fatalf("search failed: %d %s", w2.Code, w2.Body.String())
	}
	var resp map[string]interface{}
	json.NewDecoder(w2.Body).Decode(&resp)
	if resp["count"].(float64) == 0 {
		t.Error("expected search results")
	}
}

func TestAPIListCollections(t *testing.T) {
	srv := newTestServer(t)
	for _, name := range []string{"col-a", "col-b", "col-c"} {
		body, _ := json.Marshal(store.CollectionConfig{Name: name, Dimension: 10})
		req := httptest.NewRequest(http.MethodPost, "/collections", bytes.NewReader(body))
		srv.ServeHTTP(httptest.NewRecorder(), req)
	}
	req := httptest.NewRequest(http.MethodGet, "/collections", nil)
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Errorf("expected 200, got %d", w.Code)
	}
	var cols []store.CollectionConfig
	json.NewDecoder(w.Body).Decode(&cols)
	if len(cols) != 3 {
		t.Errorf("expected 3 collections, got %d", len(cols))
	}
}

func TestAPIDeleteCollection(t *testing.T) {
	srv := newTestServer(t)
	body, _ := json.Marshal(store.CollectionConfig{Name: "to-del", Dimension: 3})
	req := httptest.NewRequest(http.MethodPost, "/collections", bytes.NewReader(body))
	srv.ServeHTTP(httptest.NewRecorder(), req)

	req2 := httptest.NewRequest(http.MethodDelete, "/collections/to-del", nil)
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req2)
	if w.Code != http.StatusNoContent {
		t.Errorf("expected 204, got %d", w.Code)
	}
}

func TestAPIGetVector(t *testing.T) {
	srv := newTestServer(t)
	body, _ := json.Marshal(store.CollectionConfig{Name: "getvec", Dimension: 3})
	req := httptest.NewRequest(http.MethodPost, "/collections", bytes.NewReader(body))
	srv.ServeHTTP(httptest.NewRecorder(), req)

	vBody, _ := json.Marshal(map[string]interface{}{"values": []float32{1, 2, 3}})
	req2 := httptest.NewRequest(http.MethodPost, "/collections/getvec/vectors", bytes.NewReader(vBody))
	w2 := httptest.NewRecorder()
	srv.ServeHTTP(w2, req2)
	var v store.Vector
	json.NewDecoder(w2.Body).Decode(&v)

	req3 := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/collections/getvec/vectors/%d", v.ID), nil)
	w3 := httptest.NewRecorder()
	srv.ServeHTTP(w3, req3)
	if w3.Code != http.StatusOK {
		t.Errorf("expected 200, got %d", w3.Code)
	}
}

func TestAPINotFound(t *testing.T) {
	srv := newTestServer(t)
	req := httptest.NewRequest(http.MethodGet, "/collections/nonexistent", nil)
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusNotFound {
		t.Errorf("expected 404, got %d", w.Code)
	}
}
