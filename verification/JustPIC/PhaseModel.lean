module

@[expose] public section

namespace JustPIC.Phases

def binWeight {K : Type u} [Add K] [Zero K] (samples : List (Nat × K)) (phase : Nat) : K :=
  (samples.map (fun s => if s.1 = phase then s.2 else 0)).sum

def bins {K : Type u} [Add K] [Zero K] (n : Nat) (samples : List (Nat × K)) : List K :=
  (List.range n).map (fun j => binWeight samples (j + 1))

-- Only positive-support inputs have a physical interpretation; zero support is NaN in Julia.
def supportedRatios {K : Type u} [Add K] [Zero K] [Mul K] [Inv K] (weights : List K) : List K :=
  weights.map (fun w => w * weights.sum⁻¹)

def axisWeight {K : Type u} [Sub K] [Mul K] [Inv K] [One K] (distance spacing : K) : K :=
  1 - distance * spacing⁻¹

def spatialWeight {K : Type u} [Sub K] [Mul K] [Inv K] [One K]
    (axes : List (K × K)) : K :=
  (axes.map (fun a => axisWeight a.1 a.2)).prod

end JustPIC.Phases
