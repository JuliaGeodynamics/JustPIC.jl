module

public import Mathlib.Tactic.Linarith
public import JustPIC.SchedulingModel

public section

/-! Coverage, uniqueness, bounds, and separation for the scheduling model. -/
namespace JustPIC.Scheduling

theorem floor_bounds (a b : Int) (hb : 0 < b) :
    b * (a / b) ≤ a ∧ a < b * (a / b + 1) := by
  have h := Int.mul_ediv_add_emod a b
  have h0 := Int.emod_nonneg a (ne_of_gt hb)
  have h1 := Int.emod_lt_of_pos a hb
  constructor <;> nlinarith

theorem ceil_bounds (a b : Int) (hb : 0 < b) :
    a ≤ b * ceilDiv a b ∧ b * ceilDiv a b < a + b := by
  have h := floor_bounds (a + b - 1) b hb
  unfold ceilDiv
  constructor <;> nlinarith

theorem boundary_le_iff (p blocks b x : Int) (hB : 0 < blocks) :
    boundary p blocks b ≤ x ↔ b * p ≤ blocks * x := by
  have h := ceil_bounds (b * p) blocks hB
  change ceilDiv (b * p) blocks ≤ x ↔ _
  constructor
  · intro hx
    nlinarith
  · intro hx
    by_contra hn
    have : x + 1 ≤ ceilDiv (b * p) blocks := by omega
    nlinarith

theorem boundary_zero (p blocks : Int) (hB : 0 < blocks) :
    boundary p blocks 0 = 0 := by
  have h := ceil_bounds (0 * p) blocks hB
  change ceilDiv (0 * p) blocks = 0
  nlinarith

theorem boundary_last (p blocks : Int) (hB : 0 < blocks) :
    boundary p blocks blocks = p := by
  have h := ceil_bounds (blocks * p) blocks hB
  change ceilDiv (blocks * p) blocks = p
  nlinarith

theorem boundary_mono (p blocks a b : Int) (hp : 0 ≤ p) (hB : 0 < blocks)
    (hab : a ≤ b) : boundary p blocks a ≤ boundary p blocks b := by
  rw [boundary_le_iff _ _ _ _ hB]
  have h := (ceil_bounds (b * p) blocks hB).1
  change b * p ≤ blocks * boundary p blocks b at h
  nlinarith

theorem boundary_step_upper (p blocks b : Int) (hB : 0 < blocks) :
    boundary p blocks (b + 1) - boundary p blocks b ≤ ceilDiv p blocks := by
  have h0 := ceil_bounds (b * p) blocks hB
  have h1 := ceil_bounds ((b + 1) * p) blocks hB
  have hc := ceil_bounds p blocks hB
  change _ ≤ _ * boundary p blocks b ∧ _ * boundary p blocks b < _ at h0
  change _ ≤ _ * boundary p blocks (b + 1) ∧ _ * boundary p blocks (b + 1) < _ at h1
  by_contra hn
  have : ceilDiv p blocks + 1 ≤ boundary p blocks (b + 1) - boundary p blocks b := by omega
  nlinarith

theorem boundary_step_lower (p blocks b separation : Int) (hB : 0 < blocks)
    (hp : blocks * separation ≤ p) :
    separation ≤ boundary p blocks (b + 1) - boundary p blocks b := by
  have h0 := ceil_bounds (b * p) blocks hB
  have h1 := ceil_bounds ((b + 1) * p) blocks hB
  change _ ≤ _ * boundary p blocks b ∧ _ * boundary p blocks b < _ at h0
  change _ ≤ _ * boundary p blocks (b + 1) ∧ _ * boundary p blocks (b + 1) < _ at h1
  by_contra hn
  have : boundary p blocks (b + 1) - boundary p blocks b ≤ separation - 1 := by omega
  nlinarith

theorem periodic_cover (p blocks x : Int) (hp : 0 < p) (hB : 0 < blocks)
    (hx : 0 ≤ x ∧ x < p) :
    ∃ b k, 1 ≤ b ∧ b ≤ blocks ∧ 1 ≤ k ∧ k ≤ ceilDiv p blocks ∧
      periodicCell p blocks k b = x + 2 := by
  let q := x * blocks / p
  have hq := floor_bounds (x * blocks) p hp
  change p * q ≤ x * blocks ∧ x * blocks < p * (q + 1) at hq
  have hq0 : 0 ≤ q := by nlinarith
  have hqB : q < blocks := by nlinarith
  have hfirst : boundary p blocks q ≤ x :=
    (boundary_le_iff _ _ _ _ hB).2 (by nlinarith [hq.1])
  have hnext : x < boundary p blocks (q + 1) := by
    by_contra hn
    have := (boundary_le_iff _ _ _ _ hB).1 (show boundary p blocks (q + 1) ≤ x by omega)
    nlinarith [hq.2]
  have hstep := boundary_step_upper p blocks q hB
  refine ⟨q + 1, x - boundary p blocks q + 1, ?_, ?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · omega
  · omega
  · simp only [periodicCell, show q + 1 - 1 = q by omega]
    rw [ite_eq_left (by omega)]
    omega

theorem periodic_interval (p blocks k b : Int) (hp : 0 < p) (hB : 0 < blocks)
    (hb : 1 ≤ b ∧ b ≤ blocks) (hk : 1 ≤ k) (hcell : periodicCell p blocks k b ≠ 0) :
    0 ≤ periodicCell p blocks k b - 2 ∧ periodicCell p blocks k b - 2 < p ∧
    boundary p blocks (b - 1) ≤ periodicCell p blocks k b - 2 ∧
    periodicCell p blocks k b - 2 < boundary p blocks b := by
  have hactive : k ≤ boundary p blocks b - boundary p blocks (b - 1) := by
    by_contra hn
    simp [periodicCell, hn] at hcell
  have hfirst := boundary_mono p blocks 0 (b - 1) (le_of_lt hp) hB (by omega)
  have hlast := boundary_mono p blocks b blocks (le_of_lt hp) hB hb.2
  rw [boundary_zero p blocks hB] at hfirst
  rw [boundary_last p blocks hB] at hlast
  simp only [periodicCell, ite_eq_left hactive]
  omega

theorem periodic_unique (p blocks k b k' b' : Int) (hp : 0 < p) (hB : 0 < blocks)
    (hb : 1 ≤ b ∧ b ≤ blocks) (hb' : 1 ≤ b' ∧ b' ≤ blocks)
    (hk : 1 ≤ k) (hk' : 1 ≤ k') (hne : periodicCell p blocks k b ≠ 0)
    (heq : periodicCell p blocks k b = periodicCell p blocks k' b') :
    b = b' ∧ k = k' := by
  have h := periodic_interval p blocks k b hp hB hb hk hne
  have h' := periodic_interval p blocks k' b' hp hB hb' hk' (by omega)
  have hbb : b = b' := by
    rcases lt_trichotomy b b' with hlt | he | hgt
    · have hm := boundary_mono p blocks b (b' - 1) (le_of_lt hp) hB (by omega)
      omega
    · exact he
    · have hm := boundary_mono p blocks b' (b - 1) (le_of_lt hp) hB (by omega)
      omega
  subst b'
  have ha : k ≤ boundary p blocks b - boundary p blocks (b - 1) := by
    by_contra hn
    simp [periodicCell, hn] at hne
  have ha' : k' ≤ boundary p blocks b - boundary p blocks (b - 1) := by
    by_contra hn
    have hne' : periodicCell p blocks k' b ≠ 0 := by omega
    simp [periodicCell, hn] at hne'
  simp only [periodicCell, ite_eq_left ha, ite_eq_left ha'] at heq
  exact ⟨rfl, by omega⟩

theorem periodic_separation (p blocks k b b' separation : Int)
    (hp : 0 < p) (hB : 0 < blocks) (hs : blocks * separation ≤ p)
    (hb : 1 ≤ b) (hbb : b < b') (hb' : b' ≤ blocks)
    (ha : k ≤ boundary p blocks b - boundary p blocks (b - 1))
    (ha' : k ≤ boundary p blocks b' - boundary p blocks (b' - 1)) :
    separation ≤ periodicCell p blocks k b' - periodicCell p blocks k b ∧
    separation ≤ p - (periodicCell p blocks k b' - periodicCell p blocks k b) := by
  have hstep := boundary_step_lower p blocks (b - 1) separation hB hs
  have hm := boundary_mono p blocks b (b' - 1) (le_of_lt hp) hB (by omega)
  have hlast := boundary_step_lower p blocks (blocks - 1) separation hB hs
  have hm' := boundary_mono p blocks (b' - 1) (blocks - 1) (le_of_lt hp) hB (by omega)
  have hz := boundary_mono p blocks 0 (b - 1) (le_of_lt hp) hB (by omega)
  simp only [sub_add_cancel] at hstep hlast
  rw [boundary_last p blocks hB] at hlast
  rw [boundary_zero p blocks hB] at hz
  simp only [periodicCell, ite_eq_left ha, ite_eq_left ha']
  omega

theorem periodic_blocks (p jump : Int) (_hp : 0 < p) (hj : 0 ≤ jump) :
    0 < max (p / (2 * jump + 1)) 1 ∧
    (1 < max (p / (2 * jump + 1)) 1 →
      max (p / (2 * jump + 1)) 1 * (2 * jump + 1) ≤ p) := by
  constructor
  · omega
  · intro h
    have hq := (floor_bounds p (2 * jump + 1) (by omega)).1
    have hm : max (p / (2 * jump + 1)) 1 = p / (2 * jump + 1) := by omega
    rw [hm]
    nlinarith

theorem linear_cover (n colors i : Int) (hC : 0 < colors) (hi : 1 ≤ i ∧ i ≤ n) :
    ∃ b k, 1 ≤ b ∧ b ≤ ceilDiv n colors ∧ 1 ≤ k ∧ k ≤ colors ∧
      colors * (b - 1) + k = i := by
  let q := (i - 1) / colors
  let r := (i - 1) % colors
  have he := Int.mul_ediv_add_emod (i - 1) colors
  have hr0 := Int.emod_nonneg (i - 1) (ne_of_gt hC)
  have hr1 := Int.emod_lt_of_pos (i - 1) hC
  have hq := floor_bounds (i - 1) colors hC
  have hn := ceil_bounds n colors hC
  change colors * q + r = i - 1 at he
  change 0 ≤ r at hr0
  change r < colors at hr1
  change colors * q ≤ i - 1 ∧ i - 1 < colors * (q + 1) at hq
  have hq0 : 0 ≤ q := by nlinarith
  have hqn : q < ceilDiv n colors := by nlinarith
  refine ⟨q + 1, r + 1, by omega, by omega, by omega, by omega, ?_⟩
  nlinarith

theorem linear_unique (colors k b k' b' : Int) (hC : 0 < colors)
    (hk : 1 ≤ k ∧ k ≤ colors) (hk' : 1 ≤ k' ∧ k' ≤ colors)
    (heq : colors * (b - 1) + k = colors * (b' - 1) + k') :
    b = b' ∧ k = k' := by
  have hbb : b = b' := by
    rcases lt_trichotomy b b' with hlt | he | hgt
    · have : b + 1 ≤ b' := by omega
      nlinarith
    · exact he
    · have : b' + 1 ≤ b := by omega
      nlinarith
  exact ⟨hbb, by nlinarith⟩

theorem linear_separation (colors k b b' : Int) (hC : 0 < colors) (hbb : b < b') :
    colors ≤ (colors * (b' - 1) + k) - (colors * (b - 1) + k) := by
  have : b + 1 ≤ b' := by omega
  nlinarith

-- Separation rules out a shared destination for two radius-jump write regions.
theorem linear_disjoint (x y jump u v : Int) (hsep : 2 * jump + 1 ≤ y - x)
    (hu : -jump ≤ u ∧ u ≤ jump) (hv : -jump ≤ v ∧ v ≤ jump) :
    x + u ≠ y + v := by omega

theorem periodic_disjoint (p x y jump u v : Int) (_hp : 0 < p)
    (hsep : 2 * jump + 1 ≤ y - x) (hwrap : 2 * jump + 1 ≤ p - (y - x))
    (hu : -jump ≤ u ∧ u ≤ jump) (hv : -jump ≤ v ∧ v ≤ jump) :
    (x + u) % p ≠ (y + v) % p := by
  intro heq
  have hmod := Int.emod_eq_emod_iff_emod_sub_eq_zero.mp heq.symm
  have hpos : 0 ≤ (y + v) - (x + u) := by omega
  have hlt : (y + v) - (x + u) < p := by omega
  rw [Int.emod_eq_of_lt hpos hlt] at hmod
  omega

theorem axis_cover (n jump : Int) (periodic : Bool) (hj : 0 ≤ jump)
    (hn : if periodic then 3 ≤ n else 1 ≤ n)
    (i : Int) (hi : if periodic then 2 ≤ i ∧ i ≤ n - 1 else 1 ≤ i ∧ i ≤ n) :
    ∃ b k, 1 ≤ b ∧ b ≤ (axis n jump periodic).nblocks ∧
      1 ≤ k ∧ k ≤ (axis n jump periodic).ncolors ∧ colorCell (axis n jump periodic) k b = i := by
  cases periodic with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hn hi
    have hC : 0 < min (2 * jump + 1) n := by omega
    obtain ⟨b, k, hb0, hb1, hk0, hk1, heq⟩ := linear_cover n _ i hC hi
    refine ⟨b, k, hb0, hb1, hk0, hk1, ?_⟩
    change (if min (2 * jump + 1) n * (b - 1) + k ≤ n then
      min (2 * jump + 1) n * (b - 1) + k else 0) = i
    rw [heq, ite_eq_left hi.2]
  | true =>
    simp only [↓reduceIte] at hn hi
    have hp : 0 < n - 2 := by omega
    have hB := (periodic_blocks (n - 2) jump hp hj).1
    obtain ⟨b, k, hb0, hb1, hk0, hk1, heq⟩ := periodic_cover (n - 2) _ (i - 2) hp hB (by omega)
    refine ⟨b, k, hb0, hb1, hk0, hk1, ?_⟩
    simpa [axis, colorCell, ne_of_gt hp] using heq

theorem axis_unique (n jump : Int) (periodic : Bool) (hj : 0 ≤ jump)
    (hn : if periodic then 3 ≤ n else 1 ≤ n) (k b k' b' : Int)
    (hb : 1 ≤ b ∧ b ≤ (axis n jump periodic).nblocks)
    (hb' : 1 ≤ b' ∧ b' ≤ (axis n jump periodic).nblocks)
    (hk : 1 ≤ k ∧ k ≤ (axis n jump periodic).ncolors)
    (hk' : 1 ≤ k' ∧ k' ≤ (axis n jump periodic).ncolors)
    (hne : colorCell (axis n jump periodic) k b ≠ 0)
    (heq : colorCell (axis n jump periodic) k b = colorCell (axis n jump periodic) k' b') :
    b = b' ∧ k = k' := by
  cases periodic with
  | false =>
    have hC : 0 < min (2 * jump + 1) n := by simp at hn; omega
    have hne' : colorCell (axis n jump false) k' b' ≠ 0 := by omega
    simp only [axis, Bool.false_eq_true, ↓reduceIte, colorCell] at heq hne hne'
    split_ifs at heq hne hne' with h h' <;> try contradiction
    exact linear_unique _ k b k' b' hC hk hk' heq
  | true =>
    have hp : 0 < n - 2 := by simp at hn; omega
    have hB := (periodic_blocks (n - 2) jump hp hj).1
    simp only [axis, ↓reduceIte, colorCell, ne_of_gt hp] at hb hb' hne heq
    exact periodic_unique _ _ k b k' b' hp hB hb hb' hk.1 hk'.1 hne heq

theorem axis_bounds (n jump : Int) (periodic : Bool) (hj : 0 ≤ jump)
    (hn : if periodic then 3 ≤ n else 1 ≤ n) (k b : Int)
    (hb : 1 ≤ b ∧ b ≤ (axis n jump periodic).nblocks) (hk : 1 ≤ k)
    (hne : colorCell (axis n jump periodic) k b ≠ 0) :
    if periodic then 2 ≤ colorCell (axis n jump periodic) k b ∧
      colorCell (axis n jump periodic) k b ≤ n - 1
    else 1 ≤ colorCell (axis n jump periodic) k b ∧ colorCell (axis n jump periodic) k b ≤ n := by
  cases periodic with
  | false =>
    have hC : 0 < min (2 * jump + 1) n := by simp at hn; omega
    simp only [axis, Bool.false_eq_true, ↓reduceIte, colorCell] at hne ⊢
    split_ifs at hne ⊢ with h
    · constructor <;> nlinarith [hb.1]
    · contradiction
  | true =>
    have hp : 0 < n - 2 := by simp at hn; omega
    have hB := (periodic_blocks (n - 2) jump hp hj).1
    simp only [axis, ↓reduceIte, colorCell, ne_of_gt hp] at hb hne ⊢
    have h := periodic_interval _ _ k b hp hB hb hk hne
    omega

theorem axis_separation (n jump : Int) (periodic : Bool) (hj : 0 ≤ jump)
    (hn : if periodic then 3 ≤ n else 1 ≤ n) (k b b' : Int)
    (hb : 1 ≤ b) (hbb : b < b') (hb' : b' ≤ (axis n jump periodic).nblocks)
    (hne : colorCell (axis n jump periodic) k b ≠ 0)
    (hne' : colorCell (axis n jump periodic) k b' ≠ 0) :
    2 * jump + 1 ≤ colorCell (axis n jump periodic) k b' - colorCell (axis n jump periodic) k b ∧
    (periodic = true → 2 * jump + 1 ≤ n - 2 -
      (colorCell (axis n jump periodic) k b' - colorCell (axis n jump periodic) k b)) := by
  cases periodic with
  | false =>
    have hC : 0 < min (2 * jump + 1) n := by simp at hn; omega
    have hcount := (ceil_bounds n (min (2 * jump + 1) n) hC).2
    have hcolors : min (2 * jump + 1) n = 2 * jump + 1 := by
      by_contra h
      have he : min (2 * jump + 1) n = n := by omega
      have hb2 : 2 ≤ ceilDiv n (min (2 * jump + 1) n) := by exact le_trans (by omega) hb'
      rw [he] at hcount hC hb2
      nlinarith
    simp only [axis, Bool.false_eq_true, ↓reduceIte, colorCell] at hne hne' ⊢
    split_ifs at hne hne' ⊢ with h h' <;> try contradiction
    constructor
    · exact le_trans (le_of_eq hcolors.symm) (linear_separation _ k b b' hC hbb)
    · simp
  | true =>
    have hp : 0 < n - 2 := by simp at hn; omega
    have hB := periodic_blocks (n - 2) jump hp hj
    have hB2 : 1 < max ((n - 2) / (2 * jump + 1)) 1 := by exact lt_of_lt_of_le (by omega) hb'
    simp only [axis, ↓reduceIte, colorCell, ne_of_gt hp] at hne hne' ⊢
    let blocks := max ((n - 2) / (2 * jump + 1)) 1
    have ha : k ≤ boundary (n - 2) blocks b - boundary (n - 2) blocks (b - 1) := by
      by_contra h
      change periodicCell (n - 2) blocks k b ≠ 0 at hne
      simp [periodicCell, h] at hne
    have ha' : k ≤ boundary (n - 2) blocks b' - boundary (n - 2) blocks (b' - 1) := by
      by_contra h
      change periodicCell (n - 2) blocks k b' ≠ 0 at hne'
      simp [periodicCell, h] at hne'
    have hsep := periodic_separation _ _ k b b' (2 * jump + 1) hp hB.1 (hB.2 hB2) hb hbb hb' ha ha'
    exact ⟨hsep.1, fun _ => hsep.2⟩

theorem axis_disjoint (n jump : Int) (periodic : Bool) (hj : 0 ≤ jump)
    (hn : if periodic then 3 ≤ n else 1 ≤ n) (k b b' u v : Int)
    (hb : 1 ≤ b) (hbb : b < b') (hb' : b' ≤ (axis n jump periodic).nblocks)
    (hne : colorCell (axis n jump periodic) k b ≠ 0)
    (hne' : colorCell (axis n jump periodic) k b' ≠ 0)
    (hu : -jump ≤ u ∧ u ≤ jump) (hv : -jump ≤ v ∧ v ≤ jump) :
    if periodic then
      (colorCell (axis n jump periodic) k b + u) % (n - 2) ≠
        (colorCell (axis n jump periodic) k b' + v) % (n - 2)
    else colorCell (axis n jump periodic) k b + u ≠ colorCell (axis n jump periodic) k b' + v := by
  have hsep := axis_separation n jump periodic hj hn k b b' hb hbb hb' hne hne'
  cases periodic with
  | false => exact linear_disjoint _ _ jump u v hsep.1 hu hv
  | true => exact periodic_disjoint _ _ _ jump u v (by simp at hn; omega) hsep.1 (hsep.2 rfl) hu hv

end JustPIC.Scheduling
