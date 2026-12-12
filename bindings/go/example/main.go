// Encodes a gradient losslessly, reads it back and checks every sample; then describes a file.
package main

import (
	"bytes"
	"fmt"
	"os"

	primejpeg "github.com/alam00000/PrimeJPEG/bindings/go"
)

func main() {
	const w, h = 64, 48
	rgb := make([]byte, w*h*3)
	for i := range rgb {
		rgb[i] = byte(i * 7)
	}
	eo := primejpeg.DefaultEncodeOptions()
	eo.Lossless, eo.JP2 = true, true
	file, err := primejpeg.Encode(rgb, w, h, 3, 8, 0, false, true, &eo)
	if err != nil {
		panic(err)
	}
	doc, err := primejpeg.Open(file)
	if err != nil {
		panic(err)
	}
	defer doc.Close()
	info, _ := doc.Info()
	raw := primejpeg.DefaultDecodeOptions()
	raw.Colour = false
	back, err := doc.Decode(&raw)
	if err != nil {
		panic(err)
	}
	same := bytes.Equal(back.Samples, rgb)
	verdict := "DIFFERS"
	if same {
		verdict = "exact"
	}
	fmt.Printf("primejpeg %s: %dx%d, %d components, lossless round trip %s\n",
		primejpeg.Version(), info.Width, info.Height, info.Components, verdict)
	if !same {
		os.Exit(1)
	}
	if len(os.Args) > 1 {
		f, err := primejpeg.OpenPath(os.Args[1])
		if err != nil {
			panic(err)
		}
		defer f.Close()
		half := primejpeg.DefaultDecodeOptions()
		half.Reduce = 1
		img, err := f.Decode(&half)
		if err != nil {
			panic(err)
		}
		fmt.Printf("%s at half size: %dx%d, %d channels\n", os.Args[1], img.Width, img.Height, img.Channels)
	}
	if _, err := primejpeg.Open([]byte{1, 2, 3}); err == nil {
		os.Exit(1)
	} else {
		fmt.Printf("junk refused: %v\n", err)
	}
}
