package movy

import (
	"math"
	"sync"
	"testing"
)

const dbPath = "../../../../models/Movy-Moves.gguf"

func TestWalk(t *testing.T) {
	db, err := Load(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if db.JointCount() != 28 || db.Joint("Hips") != 0 || db.JointParent(0) != -1 {
		t.Fatal("skeleton")
	}
	c := db.NewCharacter(0, 0, 0)
	defer c.Close()
	for i := 0; i < 240; i++ {
		c.Update(Input{Move: [2]float32{0, 1}}, 1.0/60)
	}
	x, z, _ := c.Root()
	if z < 3.5 || math.Abs(float64(x)) > 0.6 {
		t.Fatalf("walked to %v %v", x, z)
	}
	if h := c.Positions()[0][1]; h < 0.85 || h > 1.05 {
		t.Fatalf("hips %v", h)
	}
}

func TestErrorsAndGoroutines(t *testing.T) {
	if _, err := Load("/no/such.gguf"); err == nil {
		t.Fatal("no error")
	}
	db, _ := Load(dbPath)
	var wg sync.WaitGroup
	z := make([]float32, 4)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			c := db.NewCharacter(0, 0, 0)
			defer c.Close()
			gait := Walk
			if g%2 == 0 {
				gait = Jog
			}
			for i := 0; i < 120; i++ {
				c.Update(Input{Move: [2]float32{0, 1}, Gait: gait}, 1.0/60)
			}
			_, z[g], _ = c.Root()
		}(g)
	}
	wg.Wait()
	if z[0] != z[2] || z[0] <= z[1] {
		t.Fatalf("%v", z)
	}
}

func TestStyles(t *testing.T) {
	db, _ := Load(dbPath)
	defer db.Close()
	old, err := db.AddStyle("../../../../models/styles/Old.gguf")
	if err != nil || db.StyleName(old) != "Old" || db.Style("Old") != old {
		t.Fatal("add style", err)
	}
	if _, err := db.AddStyle("/no/such.gguf"); err == nil {
		t.Fatal("no error")
	}
	c := db.NewCharacter(0, 0, 0)
	defer c.Close()
	c.SetStyle(old)
	for i := 0; i < 300; i++ {
		c.Update(Input{Move: [2]float32{0, 1}}, 1.0/60)
	}
	if c.Speed() > 0.5 {
		t.Fatalf("old man walks at %v", c.Speed())
	}
}
