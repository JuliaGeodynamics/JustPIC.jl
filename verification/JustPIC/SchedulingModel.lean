module

@[expose] public section

/-! Integer model of `ColorAxis` and `color_cell` in `src/Particles/move_safe.jl`.
The model uses unbounded integers; Julia correspondence assumes no integer overflow.
This module has no mathlib imports so the reference exporter stays small.
-/
namespace JustPIC.Scheduling

def ceilDiv (a b : Int) : Int := (a + b - 1) / b

structure ColorAxis where
  ncolors : Int
  nblocks : Int
  ncells : Int
  period : Int

def axis (n jump : Int) (periodic : Bool) : ColorAxis :=
  let separation := 2 * jump + 1
  if periodic then
    let period := n - 2
    let blocks := max (period / separation) 1
    ⟨ceilDiv period blocks, blocks, n, period⟩
  else
    let colors := min separation n
    ⟨colors, ceilDiv n colors, n, 0⟩

def boundary (period blocks b : Int) : Int := ceilDiv (b * period) blocks

def periodicCell (period blocks k b : Int) : Int :=
  let first := boundary period blocks (b - 1)
  let next := boundary period blocks b
  if k ≤ next - first then 1 + first + k else 0

def colorCell (a : ColorAxis) (k b : Int) : Int :=
  if a.period = 0 then
    let i := a.ncolors * (b - 1) + k
    if i ≤ a.ncells then i else 0
  else periodicCell a.period a.nblocks k b

end JustPIC.Scheduling
