package main

import (
	"crypto/sha256"
	"fmt"
)

func main() {
	data := []byte("crypto_go_model")
	hash := sha256.Sum256(data)
	fmt.Printf("SHA256: %x\n", hash)
}
