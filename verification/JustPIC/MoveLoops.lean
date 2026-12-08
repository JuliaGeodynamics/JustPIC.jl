module

public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Finset.Lattice.Fold
public import Mathlib.Tactic.Linarith

@[expose] public section

/-!
Termination of the two driver loops of `move_particles!` (`src/Particles/move_safe.jl` and
`src/Particles/move_pull.jl`), for any implementation of one round that meets the round's
specification. A round's scheduling (colors, launch order, which particle wins a free slot) is
left open: it only has to satisfy the stated properties.
-/
namespace JustPIC.MoveLoops

variable {P : Type*} {N : Nat}

attribute [local instance] Classical.propDecidable

/-! ## Sweep loop (`move_particles!`, `sweep_cells!`)

`U` is the set of particles not in their containing cell (including those outside the domain);
`j p` is the jump of `p` along each direction (`cell_jump`). -/

/-- What one `sweep_cells!` call guarantees, given `max_jump = m`, the `drop` flag, the
unsettled particles `U` before and `U'` after the sweep, and the reported `progress`:
particles only leave `U` (a moved particle lands in its containing cell); `progress` reports
exactly whether one did; particles beyond `max_jump` are left in place; and with `drop` every
particle within `max_jump` is moved or dropped. -/
structure SweepOK (j : P → Fin N → ℕ) (m : Fin N → ℕ) (drop : Bool) (U U' : Finset P)
    (progress : Bool) : Prop where
  subset : U' ⊆ U
  progress_iff : progress = true ↔ U' ≠ U
  far_stay : ∀ p ∈ U, ¬ j p ≤ m → p ∈ U'
  drop_clears : drop = true → ∀ p ∈ U', ¬ j p ≤ m

/-- The reported `jump`: the largest jump of the particles left in place, along each axis. -/
def jump (j : P → Fin N → ℕ) (U' : Finset P) : Fin N → ℕ := U'.sup j

/-- `far = any(sweep.jump .> max_jump)`. -/
def far (j : P → Fin N → ℕ) (m : Fin N → ℕ) (U' : Finset P) : Prop := ¬ jump j U' ≤ m

/-- `sweep.full`: a particle within `max_jump` was left in place. -/
def full (j : P → Fin N → ℕ) (m : Fin N → ℕ) (U' : Finset P) : Prop := ∃ p ∈ U', j p ≤ m

/-- The loop exits after a sweep that is neither `far` nor `full`; then every particle is in
its containing cell. -/
theorem exit_settled (j : P → Fin N → ℕ) (m : Fin N → ℕ) (U' : Finset P)
    (hfar : ¬ far j m U') (hfull : ¬ full j m U') : U' = ∅ := by
  unfold far at hfar; push Not at hfar
  ext p
  simp only [Finset.notMem_empty, iff_false]
  intro hp
  exact hfull ⟨p, hp, le_trans (Finset.le_sup (f := j) hp) hfar⟩

/-- Phase of the loop state: 2 while a particle lies beyond `max_jump`, then 1, then 0 once
`drop` is set. -/
noncomputable def phase (j : P → Fin N → ℕ) (m : Fin N → ℕ) (drop : Bool) (U : Finset P) : ℕ :=
  if ∃ p ∈ U, ¬ j p ≤ m then 2 else if drop then 0 else 1

noncomputable def measure (j : P → Fin N → ℕ) (m : Fin N → ℕ) (drop : Bool) (U : Finset P) : ℕ :=
  3 * U.card + phase j m drop U

/-- After a sweep that does not exit, the loop continues with `max_jump = sweep.jump` and
`drop = !(far || sweep.progress)`; the measure strictly decreases. -/
theorem sweep_decreases (j : P → Fin N → ℕ) (m : Fin N → ℕ) (drop progress : Bool)
    (U U' : Finset P) (h : SweepOK j m drop U U' progress)
    (hcont : far j m U' ∨ full j m U') :
    measure j (jump j U') (!(decide (far j m U') || progress)) U' < measure j m drop U := by
  classical
  -- the new `max_jump` covers every particle left in place
  have hcover : ¬ ∃ p ∈ U', ¬ j p ≤ jump j U' := by
    push Not; intro p hp; exact Finset.le_sup (f := j) hp
  have hph : phase j (jump j U') (!(decide (far j m U') || progress)) U' ≤ 1 := by
    unfold phase; rw [if_neg hcover]; split_ifs <;> omega
  unfold measure
  by_cases hU : U' = U
  · -- no progress: the phase drops
    have hp : progress = false := by
      cases progress
      · rfl
      · exact absurd hU (h.progress_iff.mp rfl)
    subst hU
    rcases hcont with hfar | hfull
    · -- a particle lay beyond `max_jump`, so the old phase was 2
      have hold : ∃ p ∈ U', ¬ j p ≤ m := by
        by_contra hno; push Not at hno
        exact hfar (Finset.sup_le hno)
      have h2 : phase j m drop U' = 2 := by unfold phase; rw [if_pos hold]
      omega
    · -- no particle beyond `max_jump` (else `far`), and `drop` was off (else none is left
      -- within it); the loop now sets `drop`, and the phase drops from 1 to 0
      obtain ⟨q, hq, hqm⟩ := hfull
      have hdrop : drop = false := by
        cases drop
        · rfl
        · exact absurd hqm (h.drop_clears rfl q hq)
      by_cases hfar : far j m U'
      · have hold : ∃ p ∈ U', ¬ j p ≤ m := by
          by_contra hno; push Not at hno
          exact hfar (Finset.sup_le hno)
        have h2 : phase j m drop U' = 2 := by unfold phase; rw [if_pos hold]
        omega
      · have hnot : ¬ ∃ p ∈ U', ¬ j p ≤ m := by
          push Not; intro q hq
          unfold far at hfar; push Not at hfar
          exact le_trans (Finset.le_sup (f := j) hq) hfar
        have h1 : phase j m drop U' = 1 := by unfold phase; rw [if_neg hnot, hdrop]; rfl
        have h0 : phase j (jump j U') (!(decide (far j m U') || progress)) U' = 0 := by
          unfold phase; rw [if_neg hcover, hp]; simp [hfar]
        omega
  · -- progress: a particle left `U`
    have hlt : U'.card < U.card := Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr ⟨h.subset, hU⟩)
    have : phase j m drop U ≥ 0 := Nat.zero_le _
    omega

/-- The sweep loop ends: along any run in which every sweep meets `SweepOK` and the loop
updates its state as `move_particles!` does, some sweep exits within `measure` sweeps of the
start, and then every particle is settled. -/
theorem sweep_loop_terminates (j : P → Fin N → ℕ) (U : ℕ → Finset P) (m : ℕ → Fin N → ℕ)
    (drop progress : ℕ → Bool)
    (hsweep : ∀ k, SweepOK j (m k) (drop k) (U k) (U (k + 1)) (progress k))
    (hnext : ∀ k, (far j (m k) (U (k + 1)) ∨ full j (m k) (U (k + 1))) →
      m (k + 1) = jump j (U (k + 1)) ∧
      drop (k + 1) = !(decide (far j (m k) (U (k + 1))) || progress k)) :
    ∃ k ≤ measure j (m 0) (drop 0) (U 0),
      ¬ far j (m k) (U (k + 1)) ∧ ¬ full j (m k) (U (k + 1)) ∧ U (k + 1) = ∅ := by
  classical
  by_contra hno
  push Not at hno
  have hcont : ∀ k ≤ measure j (m 0) (drop 0) (U 0),
      far j (m k) (U (k + 1)) ∨ full j (m k) (U (k + 1)) := by
    intro k hk
    by_contra hc; push Not at hc
    exact Finset.nonempty_iff_ne_empty.mp (hno k hk hc.1 hc.2) (exit_settled j _ _ hc.1 hc.2)
  have key : ∀ k ≤ measure j (m 0) (drop 0) (U 0) + 1,
      measure j (m k) (drop k) (U k) + k ≤ measure j (m 0) (drop 0) (U 0) := by
    intro k
    induction k with
    | zero => intro _; simp
    | succ k ih =>
      intro hk
      have hc := hcont k (by omega)
      obtain ⟨hm, hd⟩ := hnext k hc
      have hdec := sweep_decreases j (m k) (drop k) (progress k) (U k) (U (k + 1)) (hsweep k) hc
      rw [← hm, ← hd] at hdec
      have := ih (by omega)
      omega
  have := key _ le_rfl
  omega

/-! ## Pull loop (`pull_particles!`)

`W` is the set of particles still waiting to leave their cell (codes other than `SLOT_STAY`).
`level` is 0, 1, or 2. -/

/-- What one pull-and-clear round guarantees: particles only stop waiting; `progress` reports
exactly whether one did; at level 2 every waiting particle is dropped. -/
structure RoundOK (level : ℕ) (W W' : Finset P) (progress : Bool) : Prop where
  subset : W' ⊆ W
  progress_iff : progress = true ↔ W' ≠ W
  level_two : level = 2 → W' = ∅

/-- The next level: back to 0 after progress, else one higher. -/
def nextLevel (level : ℕ) (progress : Bool) : ℕ := if progress then 0 else level + 1

/-- A round that leaves particles waiting decreases `3 |W| + (2 - level)`, and the level never
exceeds 2. -/
theorem round_decreases (level : ℕ) (hl : level ≤ 2) (W W' : Finset P) (progress : Bool)
    (h : RoundOK level W W' progress) (hpend : W' ≠ ∅) :
    nextLevel level progress ≤ 2 ∧
      3 * W'.card + (2 - nextLevel level progress) < 3 * W.card + (2 - level) := by
  have hl2 : level ≠ 2 := fun e => hpend (h.level_two e)
  unfold nextLevel
  cases progress
  · have : W' = W := by
      by_contra hne; exact absurd (h.progress_iff.mpr hne) (by simp)
    subst this; simp; omega
  · have hne : W' ≠ W := h.progress_iff.mp rfl
    have hlt : W'.card < W.card :=
      Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr ⟨h.subset, hne⟩)
    simp; omega

/-- The pull loop ends: along any run of rounds meeting `RoundOK`, starting at level 0, the
waiting set is empty within `3 |W₀| + 2` rounds. -/
theorem pull_loop_terminates (W : ℕ → Finset P) (level : ℕ → ℕ) (progress : ℕ → Bool)
    (h0 : level 0 = 0)
    (hround : ∀ k, RoundOK (level k) (W k) (W (k + 1)) (progress k))
    (hnext : ∀ k, W (k + 1) ≠ ∅ → level (k + 1) = nextLevel (level k) (progress k)) :
    ∃ k ≤ 3 * (W 0).card + 2, W (k + 1) = ∅ := by
  by_contra hno
  push Not at hno
  have key : ∀ k ≤ 3 * (W 0).card + 3,
      level k ≤ 2 ∧ 3 * (W k).card + (2 - level k) + k ≤ 3 * (W 0).card + 2 := by
    intro k
    induction k with
    | zero => intro _; simp [h0]
    | succ k ih =>
      intro hk
      obtain ⟨hl, hm⟩ := ih (by omega)
      have hpend := Finset.nonempty_iff_ne_empty.mp (hno k (by omega))
      obtain ⟨hl', hdec⟩ := round_decreases (level k) hl (W k) (W (k + 1)) (progress k)
        (hround k) hpend
      rw [hnext k hpend]
      exact ⟨hl', by omega⟩
  have := key _ le_rfl
  omega

end JustPIC.MoveLoops
