// Standalone SM4-GCM benchmark. Test inputs are deterministic and public.
package main

// #include "bridge.h"
import "C"

import (
	"bytes"
	"crypto/cipher"
	"encoding/binary"
	"fmt"
	"log"
	"os"
	"runtime"
	"strconv"
	"sync"
	"time"
	"unsafe"

	"github.com/emmansun/gmsm/sm4"
)

const warmup, rounds = 3, 10

func ptr(b []byte) *C.uint8_t { return (*C.uint8_t)(unsafe.Pointer(&b[0])) }

func bench(trial, batch, size, workers int) {
	runtime.GOMAXPROCS(workers)
	keys, ivs, aad := make([]byte, batch*16), make([]byte, batch*12), make([]byte, batch*13)
	msg, ct, tags := make([]byte, batch*size), make([]byte, batch*size), make([]byte, batch*16)
	sealed := make([]byte, batch*(size+16))
	ao, al, mo, ml := make([]C.size_t, batch), make([]C.size_t, batch), make([]C.size_t, batch), make([]C.size_t, batch)
	C.prepare_inputs(C.int(trial), C.size_t(batch), C.size_t(size), ptr(keys), ptr(ivs), ptr(aad), ptr(msg))
	for i := range batch {
		ao[i], al[i], mo[i], ml[i] = C.size_t(i*13), 13, C.size_t(i*size), C.size_t(size)
	}
	block, err := sm4.NewCipher(keys[:16])
	if err != nil {
		log.Fatal(err)
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("batch=%d size=%d workers=%d block=%T gcm=%T", batch, size, workers, block, aead)

	// Include key expansion and construction of each independent AEAD object.
	encryptRange := func(start, end int) {
		for i := start; i < end; i++ {
			b, err := sm4.NewCipher(keys[16*i : 16*(i+1)])
			if err != nil {
				log.Fatal(err)
			}
			g, err := cipher.NewGCM(b)
			if err != nil {
				log.Fatal(err)
			}
			offset := i * (size + 16)
			dst := sealed[offset : offset : offset+size+16]
			out := g.Seal(dst, ivs[12*i:12*(i+1)], msg[size*i:size*(i+1)], aad[13*i:13*(i+1)])
			if len(out) != size+16 || &out[0] != &sealed[offset] {
				log.Fatal("unexpected Seal destination or length")
			}
		}
	}
	for r := -warmup; r < rounds; r++ {
		for i := range batch {
			binary.LittleEndian.PutUint32(ivs[i*12:], uint32(r+warmup))
		}
		first := (r + warmup + trial) & 1
		var elapsed [2]time.Duration
		for j := range 2 {
			side := first ^ j
			if side == 0 {
				for i := range ct {
					ct[i] = 0x5e
				}
				for i := range tags {
					tags[i] = 0x5e
				}
				start := time.Now()
				ok := C.encrypt_opensmx(C.size_t(batch), C.size_t(size), ptr(keys), ptr(ivs), ptr(aad), &ao[0], &al[0],
					ptr(msg), &mo[0], &ml[0], ptr(ct), ptr(tags))
				elapsed[0] = time.Since(start)
				if ok != 1 {
					log.Fatal("OpenSMX call failed")
				}
			} else {
				for i := range sealed {
					sealed[i] = 0x3e
				}
				start := time.Now()
				if workers == 1 {
					encryptRange(0, batch)
				} else {
					var wg sync.WaitGroup
					for w := range workers {
						wg.Go(func() { encryptRange(batch*w/workers, batch*(w+1)/workers) })
					}
					wg.Wait()
				}
				elapsed[1] = time.Since(start)
			}
		}
		for i := range batch {
			offset := i * (size + 16)
			if !bytes.Equal(ct[size*i:size*(i+1)], sealed[offset:offset+size]) ||
				!bytes.Equal(tags[16*i:16*(i+1)], sealed[offset+size:offset+size+16]) {
				log.Fatalf("SM4-GCM mismatch trial=%d batch=%d round=%d item=%d", trial, batch, r, i)
			}
		}
		if elapsed[0] <= 0 || elapsed[1] <= 0 {
			log.Fatal("invalid duration")
		}
		if r >= 0 {
			if _, err := fmt.Printf("%d,%d,%d,%d,%d,%s,%.8f,%.8f,%d,%d\n", trial, batch, size, workers, r,
				[2]string{"OpenSMX", "gmsm"}[first], elapsed[0].Seconds()*1000, elapsed[1].Seconds()*1000, len(ct), len(tags)); err != nil {
				log.Fatal(err)
			}
		}
	}
}

func main() {
	runtime.LockOSThread()
	log.SetFlags(0)
	if len(os.Args) != 2 {
		log.Fatal("usage: gmsm_pair <trial number 1, 2 or 3>")
	}
	trial, err := strconv.Atoi(os.Args[1])
	if err != nil || trial < 1 || trial > 3 {
		log.Fatal("trial must be 1, 2 or 3")
	}
	fmt.Println("trial,batch,payload_per_msg,threads,round,first,opensmx_ms,gmsm_ms,checked_bytes,checked_tag_bytes")
	bench(trial, 16384, 1024, 20)
	bench(trial, 1, 1<<20, 1)
	log.Print("SM4-GCM PASS: every byte of ciphertext and every 128-bit tag checked.")
}
