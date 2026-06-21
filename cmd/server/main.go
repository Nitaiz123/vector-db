// Command server is the vector database HTTP server.
package main

import (
	"flag"
	"log"
	"net/http"

	"github.com/Nitaiz123/vector-db/internal/api"
	"github.com/Nitaiz123/vector-db/internal/store"
)

func main() {
	addr := flag.String("addr", ":6333", "listen address")
	dataDir := flag.String("data-dir", "./data", "data directory for WAL and snapshots")
	flag.Parse()

	db := store.NewDB(*dataDir)
	defer db.Close()

	srv := api.New(db)
	log.Printf("Vector DB listening on %s", *addr)
	if err := http.ListenAndServe(*addr, srv); err != nil {
		log.Fatalf("server error: %v", err)
	}
}
