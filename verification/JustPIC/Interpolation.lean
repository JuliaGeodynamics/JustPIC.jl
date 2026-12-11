module

public import Mathlib.Algebra.BigOperators.Ring.List
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
Exact-arithmetic model of `src/Interpolations/ndlerp.jl`.
Coordinates are highest dimension first (Julia's coordinate tuple reversed).
A vertex's Boolean list has the same order: false selects the lower half.
-/
namespace JustPIC

def lerp {K : Type*} [Field K] (t a b : K) : K :=
  t * b + (-t * a + a)

theorem lerp_eq {K : Type*} [Field K] (t a b : K) :
    lerp t a b = (1 - t) * a + t * b := by
  unfold lerp
  ring

@[simp] theorem lerp_zero {K : Type*} [Field K] (a b : K) : lerp 0 a b = a := by
  simp [lerp]

@[simp] theorem lerp_one {K : Type*} [Field K] (a b : K) : lerp 1 a b = b := by
  simp [lerp]

@[simp] theorem lerp_constant {K : Type*} [Field K] (t a : K) : lerp t a a = a := by
  unfold lerp
  ring

def interpolate {K : Type*} [Field K] : List K → (List Bool → K) → K
  | [], v => v []
  | t :: ts, v => lerp t
      (interpolate ts (fun b => v (false :: b)))
      (interpolate ts (fun b => v (true :: b)))

def bitValue {K : Type*} [Zero K] [One K] (b : Bool) : K := if b then 1 else 0

theorem interpolate_corner {K : Type*} [Field K] (bits : List Bool) (v : List Bool → K) :
    interpolate (bits.map bitValue) v = v bits := by
  induction bits generalizing v with
  | nil => rfl
  | cons b bs ih =>
    cases b <;> simp [interpolate, bitValue, ih]

theorem interpolate_constant {K : Type*} [Field K] (ts : List K) (a : K) :
    interpolate ts (fun _ => a) = a := by
  induction ts with
  | nil => rfl
  | cons t ts ih => simp [interpolate, ih]

theorem lerp_bounds {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (t a b lo hi : K) (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (ha0 : lo ≤ a) (ha1 : a ≤ hi) (hb0 : lo ≤ b) (hb1 : b ≤ hi) :
    lo ≤ lerp t a b ∧ lerp t a b ≤ hi := by
  rw [lerp_eq]
  constructor <;> nlinarith [mul_nonneg (sub_nonneg.mpr ht1) (sub_nonneg.mpr ha0),
    mul_nonneg ht0 (sub_nonneg.mpr hb0),
    mul_nonneg (sub_nonneg.mpr ht1) (sub_nonneg.mpr ha1),
    mul_nonneg ht0 (sub_nonneg.mpr hb1)]

theorem interpolate_bounds {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (ts : List K) (v : List Bool → K) (lo hi : K)
    (ht : ∀ t ∈ ts, 0 ≤ t ∧ t ≤ 1)
    (hv : ∀ b, b.length = ts.length → lo ≤ v b ∧ v b ≤ hi) :
    lo ≤ interpolate ts v ∧ interpolate ts v ≤ hi := by
  induction ts generalizing v with
  | nil => exact hv [] rfl
  | cons t ts ih =>
    have hts : ∀ s ∈ ts, 0 ≤ s ∧ s ≤ 1 := fun s hs => ht s (by simp [hs])
    have h0 := ih (fun b => v (false :: b)) hts (fun b hb => hv _ (by simp [hb]))
    have h1 := ih (fun b => v (true :: b)) hts (fun b hb => hv _ (by simp [hb]))
    exact lerp_bounds t _ _ lo hi (ht t (by simp)).1 (ht t (by simp)).2
      h0.1 h0.2 h1.1 h1.2

def affine {K : Type*} [Field K] (c : K) (coeffs xs : List K) : K :=
  c + (coeffs.zipWith (· * ·) xs).sum

theorem interpolate_affine {K : Type*} [Field K] (ts coeffs : List K)
    (hlen : coeffs.length = ts.length) (c : K) :
    interpolate ts (fun b => affine c coeffs (b.map bitValue)) = affine c coeffs ts := by
  induction ts generalizing coeffs c with
  | nil =>
    have : coeffs = [] := List.eq_nil_of_length_eq_zero hlen
    subst coeffs
    simp [interpolate, affine]
  | cons t ts ih =>
    cases coeffs with
    | nil => simp at hlen
    | cons a coeffs =>
      have hlen' : coeffs.length = ts.length := by simpa using hlen
      have h0 : (fun b => affine c (a :: coeffs) ((false :: b).map bitValue)) =
          (fun b => affine c coeffs (b.map bitValue)) := by
        funext b
        simp [affine, bitValue]
      have h1 : (fun b => affine c (a :: coeffs) ((true :: b).map bitValue)) =
          (fun b => affine (c + a) coeffs (b.map bitValue)) := by
        funext b
        simp [affine, bitValue]
        ring
      simp only [interpolate, h0, h1, ih coeffs hlen']
      simp [affine, lerp]
      ring

def weights {K : Type*} [Field K] : List K → List K
  | [] => [1]
  | t :: ts => (weights ts).map ((1 - t) * ·) ++ (weights ts).map (t * ·)

theorem weights_sum {K : Type*} [Field K] (ts : List K) : (weights ts).sum = 1 := by
  induction ts with
  | nil => simp [weights]
  | cons t ts ih =>
    have hm (r : K) : ((weights ts).map (fun x => r * x)).sum = r * (weights ts).sum := by
      simpa only [id_eq, List.map_id] using List.sum_map_mul_left (weights ts) id r
    rw [weights, List.sum_append, hm, hm, ih]
    ring

theorem weights_nonneg {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (ts : List K) (ht : ∀ t ∈ ts, 0 ≤ t ∧ t ≤ 1) :
    ∀ w ∈ weights ts, 0 ≤ w := by
  induction ts with
  | nil => simp [weights]
  | cons t ts ih =>
    have hts : ∀ s ∈ ts, 0 ≤ s ∧ s ≤ 1 := fun s hs => ht s (by simp [hs])
    intro w hw
    simp only [weights, List.mem_append, List.mem_map] at hw
    rcases hw with ⟨a, ha, rfl⟩ | ⟨a, ha, rfl⟩
    · exact mul_nonneg (sub_nonneg.mpr (ht t (by simp)).2) (ih hts a ha)
    · exact mul_nonneg (ht t (by simp)).1 (ih hts a ha)

end JustPIC
