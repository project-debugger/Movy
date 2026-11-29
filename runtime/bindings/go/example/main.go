// go run ./example ../../../models/Movy-Moves.gguf
package main

import (
	"fmt"
	"os"

	"movy/movy"
)

func main() {
	path := "models/Movy-Moves.gguf"
	if len(os.Args) > 1 {
		path = os.Args[1]
	}
	db, err := movy.Load(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	hero := db.NewCharacter(0, 0, 0)
	head := db.Joint("Head")
	for frame := 0; frame < 6*60; frame++ {
		t := float32(frame) / 60
		in := movy.Input{Move: [2]float32{0, 1}, Gait: movy.Walk, Jump: frame == 240}
		if t > 2 {
			in.Move = [2]float32{1, 0}
		}
		if t > 3 {
			in.Gait = movy.Jog
		}
		hero.Update(in, 1.0/60)
		if frame%60 == 0 {
			x, z, yaw := hero.Root()
			fmt.Printf("t=%.0fs root (%5.2f, %5.2f) yaw %5.2f  %.2f m/s  head y %.2f\n", t, x, z, yaw, hero.Speed(), hero.Positions()[head][1])
		}
	}
}
