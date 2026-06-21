// Package api implements the HTTP API for the vector database.
//
// Endpoints:
//   POST   /collections                        — create collection
//   GET    /collections                        — list collections
//   GET    /collections/:name                  — get collection info
//   DELETE /collections/:name                  — delete collection
//   POST   /collections/:name/vectors          — insert vector
//   GET    /collections/:name/vectors/:id      — get vector by ID
//   DELETE /collections/:name/vectors/:id      — delete vector
//   POST   /collections/:name/search           — nearest neighbor search
//   GET    /health                             — health check
package api

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/Nitaiz123/vector-db/internal/store"
)

// Server is the HTTP API server.
type Server struct {
	db  *store.DB
	mux *http.ServeMux
}

// New creates a new API server.
func New(db *store.DB) *Server {
	s := &Server{db: db, mux: http.NewServeMux()}
	s.registerRoutes()
	return s
}

// ServeHTTP implements http.Handler.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func (s *Server) registerRoutes() {
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/collections", s.handleCollections)
	s.mux.HandleFunc("/collections/", s.handleCollectionRoutes)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	s.writeJSON(w, http.StatusOK, map[string]interface{}{
		"status":      "ok",
		"timestamp":   time.Now().UTC(),
		"collections": len(s.db.ListCollections()),
	})
}

func (s *Server) handleCollections(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		s.writeJSON(w, http.StatusOK, s.db.ListCollections())
	case http.MethodPost:
		var cfg store.CollectionConfig
		if err := json.NewDecoder(r.Body).Decode(&cfg); err != nil {
			s.writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		c, err := s.db.CreateCollection(cfg)
		if err != nil {
			s.writeError(w, http.StatusConflict, err.Error())
			return
		}
		s.writeJSON(w, http.StatusCreated, map[string]interface{}{
			"name":      c.Config().Name,
			"dimension": c.Config().Dimension,
			"metric":    c.Config().Metric,
			"count":     0,
		})
	default:
		s.writeError(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}

func (s *Server) handleCollectionRoutes(w http.ResponseWriter, r *http.Request) {
	// Parse path: /collections/:name[/vectors[/:id][/search]]
	path := strings.TrimPrefix(r.URL.Path, "/collections/")
	parts := strings.SplitN(path, "/", 3)

	collName := parts[0]
	if collName == "" {
		s.writeError(w, http.StatusBadRequest, "collection name required")
		return
	}

	if len(parts) == 1 {
		// /collections/:name
		s.handleCollection(w, r, collName)
		return
	}

	resource := parts[1]
	if resource != "vectors" && resource != "search" {
		s.writeError(w, http.StatusNotFound, "unknown resource: "+resource)
		return
	}

	if resource == "search" {
		s.handleSearch(w, r, collName)
		return
	}

	if len(parts) == 2 {
		// /collections/:name/vectors
		s.handleVectors(w, r, collName)
		return
	}

	// /collections/:name/vectors/:id
	s.handleVectorByID(w, r, collName, parts[2])
}

func (s *Server) handleCollection(w http.ResponseWriter, r *http.Request, name string) {
	switch r.Method {
	case http.MethodGet:
		c, err := s.db.GetCollection(name)
		if err != nil {
			s.writeError(w, http.StatusNotFound, err.Error())
			return
		}
		cfg := c.Config()
		s.writeJSON(w, http.StatusOK, map[string]interface{}{
			"name":            cfg.Name,
			"dimension":       cfg.Dimension,
			"metric":          cfg.Metric,
			"m":               cfg.M,
			"ef_construction": cfg.EfConstruction,
			"ef_search":       cfg.EfSearch,
			"count":           c.Count(),
		})
	case http.MethodDelete:
		if err := s.db.DeleteCollection(name); err != nil {
			s.writeError(w, http.StatusNotFound, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	default:
		s.writeError(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}

func (s *Server) handleVectors(w http.ResponseWriter, r *http.Request, collName string) {
	if r.Method != http.MethodPost {
		s.writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	c, err := s.db.GetCollection(collName)
	if err != nil {
		s.writeError(w, http.StatusNotFound, err.Error())
		return
	}

	var req struct {
		Values   []float32              `json:"values"`
		Metadata map[string]interface{} `json:"metadata"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		s.writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	v, err := c.Insert(req.Values, req.Metadata)
	if err != nil {
		s.writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.writeJSON(w, http.StatusCreated, v)
}

func (s *Server) handleVectorByID(w http.ResponseWriter, r *http.Request, collName, idStr string) {
	id, err := strconv.ParseUint(idStr, 10, 64)
	if err != nil {
		s.writeError(w, http.StatusBadRequest, "invalid vector ID")
		return
	}

	c, err := s.db.GetCollection(collName)
	if err != nil {
		s.writeError(w, http.StatusNotFound, err.Error())
		return
	}

	switch r.Method {
	case http.MethodGet:
		v, err := c.Get(id)
		if err != nil {
			s.writeError(w, http.StatusNotFound, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, v)
	case http.MethodDelete:
		if err := c.Delete(id); err != nil {
			s.writeError(w, http.StatusNotFound, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	default:
		s.writeError(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request, collName string) {
	if r.Method != http.MethodPost {
		s.writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}

	c, err := s.db.GetCollection(collName)
	if err != nil {
		s.writeError(w, http.StatusNotFound, err.Error())
		return
	}

	var req struct {
		Query         []float32              `json:"query"`
		K             int                    `json:"k"`
		Filter        map[string]interface{} `json:"filter"`
		IncludeValues bool                   `json:"include_values"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		s.writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.K <= 0 {
		req.K = 10
	}

	start := time.Now()
	results, err := c.Search(req.Query, req.K, req.Filter, req.IncludeValues)
	if err != nil {
		s.writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	s.writeJSON(w, http.StatusOK, map[string]interface{}{
		"results":       results,
		"count":         len(results),
		"latency_ms":    float64(time.Since(start).Microseconds()) / 1000.0,
	})
}

func (s *Server) writeJSON(w http.ResponseWriter, status int, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func (s *Server) writeError(w http.ResponseWriter, status int, msg string) {
	s.writeJSON(w, status, map[string]string{"error": fmt.Sprintf("%s", msg)})
}
