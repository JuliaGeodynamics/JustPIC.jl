module

public import Mathlib.Algebra.BigOperators.Ring.List
public import Mathlib.Algebra.Order.BigOperators.Group.List
public import Mathlib.Tactic.Linarith
public import JustPIC.PhaseModel

public section

namespace JustPIC.Phases

theorem one_hot_sum {K : Type*} [Field K] (n phase : Nat) (w : K)
    (hp : 1 ≤ phase ∧ phase ≤ n) :
    ((List.range n).map (fun j => if phase = j + 1 then w else 0)).sum = w := by
  have hlt : phase - 1 < n := by omega
  have he : phase = phase - 1 + 1 := by omega
  rw [List.sum_map_eq_nsmul_single (phase - 1) _ (by
    intro j hj _
    have : phase ≠ j + 1 := by omega
    simp [this])]
  simp only [List.count_range, ite_eq_left hlt, ite_eq_left he, one_nsmul]

theorem bins_sum {K : Type*} [Field K] (n : Nat) (samples : List (Nat × K))
    (hv : ∀ s ∈ samples, 1 ≤ s.1 ∧ s.1 ≤ n) :
    (bins n samples).sum = (samples.map Prod.snd).sum := by
  induction samples with
  | nil => simp [bins, binWeight]
  | cons s samples ih =>
    have hs := hv s (by simp)
    have ht : ∀ t ∈ samples, 1 ≤ t.1 ∧ t.1 ≤ n := fun t ht => hv t (by simp [ht])
    simp only [bins, binWeight, List.map_cons, List.sum_cons, List.sum_map_add]
    rw [one_hot_sum n s.1 s.2 hs]
    exact congrArg (s.2 + ·) (ih ht)

theorem bins_nonneg {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (n : Nat) (samples : List (Nat × K)) (hw : ∀ s ∈ samples, 0 ≤ s.2) :
    ∀ w ∈ bins n samples, 0 ≤ w := by
  intro w hmem
  obtain ⟨j, _, rfl⟩ := List.mem_map.mp hmem
  apply List.sum_nonneg
  intro x hx
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
  split_ifs
  · exact hw s hs
  · exact le_refl 0

theorem supported_sum {K : Type*} [Field K] (weights : List K) (h : weights.sum ≠ 0) :
    (supportedRatios weights).sum = 1 := by
  have hm := List.sum_map_mul_right weights id weights.sum⁻¹
  simpa only [supportedRatios, id_eq, List.map_id, mul_inv_cancel₀ h] using hm

theorem supported_bounds {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (weights : List K) (hw : ∀ w ∈ weights, 0 ≤ w) (hs : 0 < weights.sum) :
    ∀ r ∈ supportedRatios weights, 0 ≤ r ∧ r ≤ 1 := by
  intro r hr
  obtain ⟨w, hmem, rfl⟩ := List.mem_map.mp hr
  constructor
  · exact mul_nonneg (hw w hmem) (inv_nonneg.mpr (le_of_lt hs))
  · rw [← div_eq_mul_inv]
    exact (div_le_one₀ hs).mpr (List.single_le_sum hw w hmem)

theorem phase_fractions {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (n : Nat) (samples : List (Nat × K))
    (hv : ∀ s ∈ samples, 1 ≤ s.1 ∧ s.1 ≤ n)
    (hw : ∀ s ∈ samples, 0 ≤ s.2) (hs : 0 < (samples.map Prod.snd).sum) :
    (supportedRatios (bins n samples)).sum = 1 ∧
    ∀ r ∈ supportedRatios (bins n samples), 0 ≤ r ∧ r ≤ 1 := by
  have hsum : 0 < (bins n samples).sum := by rw [bins_sum n samples hv]; exact hs
  exact ⟨supported_sum _ (ne_of_gt hsum), supported_bounds _ (bins_nonneg n samples hw) hsum⟩

theorem axis_weight_bounds {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (distance spacing : K) (hd : 0 < spacing) (h0 : 0 ≤ distance) (h : distance ≤ spacing) :
    0 ≤ axisWeight distance spacing ∧ axisWeight distance spacing ≤ 1 := by
  have hlo := div_nonneg h0 (le_of_lt hd)
  have hhi := (div_le_one₀ hd).mpr h
  simp only [axisWeight, ← div_eq_mul_inv]
  constructor <;> linarith

theorem spatial_weight_bounds {K : Type*} [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (axes : List (K × K))
    (hv : ∀ a ∈ axes, 0 < a.2 ∧ 0 ≤ a.1 ∧ a.1 ≤ a.2) :
    0 ≤ spatialWeight axes ∧ spatialWeight axes ≤ 1 := by
  induction axes with
  | nil => simp [spatialWeight]
  | cons a axes ih =>
    have ha := hv a (by simp)
    have hhead := axis_weight_bounds a.1 a.2 ha.1 ha.2.1 ha.2.2
    have htail := ih (fun a ha => hv a (by simp [ha]))
    change 0 ≤ axisWeight a.1 a.2 * spatialWeight axes ∧
      axisWeight a.1 a.2 * spatialWeight axes ≤ 1
    refine ⟨mul_nonneg hhead.1 htail.1, ?_⟩
    calc
      _ ≤ 1 * spatialWeight axes := mul_le_mul_of_nonneg_right hhead.2 htail.1
      _ ≤ 1 := by simpa using htail.2

end JustPIC.Phases
