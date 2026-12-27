//! A search pilot: flat Monte Carlo over the legal moves, with the baseline playing the rollouts.
//!
//! At a priority, attack or block decision it tries each candidate move in several guessed worlds
//! ([`Game::determinize`]: the opponent's hand and both libraries redealt from what's hidden), plays
//! each game to the end with the baseline on both sides, and keeps the move that won most. It never
//! looks at hidden cards: every rollout starts from a guess. Every other decision (mulligans,
//! targets, discards, choices mid-resolution) goes to the baseline.
//!
//! Rollout `i` uses the same guessed world for every candidate (common random numbers), so the
//! candidates are compared on equal footing.

use crate::baseline;
use crate::game::{Action, Game, Outcome, Pending, PlayerId};
use crate::rng::Rng;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Rollouts per candidate move.
    pub rollouts: u32,
    /// The most moves to compare; the baseline's own choice is always one of them.
    pub max_candidates: usize,
    /// A rollout still going after this many actions counts as a draw.
    pub max_actions: u32,
    /// A rollout whose game has made more objects than this counts as a draw. Some boards grow
    /// exponentially (Homunculus Horde copying itself with an extra draw each turn), and each action
    /// gets slower as they do: one decision once ran for minutes.
    pub max_objects: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            rollouts: 16,
            max_candidates: 8,
            max_actions: 5_000,
            max_objects: 2_000,
        }
    }
}

/// Moves that differ only in which copy of the same card they use are the same move.
#[derive(PartialEq, Eq)]
enum Key {
    Land(usize),
    Cast(usize),
    Other(Action),
}

fn key(g: &Game, a: Action) -> Key {
    match a {
        Action::PlayLand(c) => Key::Land(g.obj(c).def),
        Action::Cast(c) => Key::Cast(g.obj(c).def),
        _ => Key::Other(a),
    }
}

/// The moves worth comparing: the baseline's pick first, then the rest without duplicates.
fn candidates(g: &Game, legal: &[Action], max: usize) -> Vec<Action> {
    let mut out = vec![baseline::choose(g, legal)];
    let mut keys = vec![key(g, out[0])];
    for &a in legal {
        if out.len() >= max {
            break;
        }
        let k = key(g, a);
        if !keys.contains(&k) {
            keys.push(k);
            out.push(a);
        }
    }
    out
}

/// Plays `g` to the end with the baseline on both sides: 1 if `p` wins, 0.5 for a draw (or past
/// either limit).
fn playout(mut g: Game, p: PlayerId, cfg: &Config) -> f64 {
    for _ in 0..cfg.max_actions {
        if g.objects.len() > cfg.max_objects {
            return 0.5;
        }
        if let Some(o) = g.result {
            return match o {
                Outcome::Winner(w) => (w == p) as u8 as f64,
                Outcome::Draw => 0.5,
            };
        }
        if baseline_step(&mut g).is_err() {
            return 0.5;
        }
    }
    0.5
}

fn baseline_step(g: &mut Game) -> Result<Vec<crate::Event>, crate::RulesError> {
    if baseline::automatic_priority_pass(g) {
        g.apply_priority_pass()
    } else {
        g.apply_selected(baseline::choose)
    }
}

fn best_candidate(candidates: &[Action], max_score: f64, mut score: impl FnMut(Action) -> f64) -> Action {
    let mut best = (f64::MIN, candidates[0]);
    for &action in candidates {
        let total = score(action);
        // Ties go to the earlier candidate. Once it reaches the ceiling, later candidates
        // can't beat it; their cloned games and per-world seeds don't affect this result.
        if total > best.0 {
            best = (total, action);
            if total == max_score {
                break;
            }
        }
    }
    best.1
}

/// The pilot's choice from `legal` (which must be `g.legal_actions()`), searching with `seed`.
pub fn choose(g: &Game, legal: &[Action], cfg: &Config, seed: u64) -> Action {
    let searched = matches!(
        g.pending,
        Pending::Priority(_) | Pending::DeclareAttackers(_) | Pending::DeclareBlockers(_)
    );
    let Some(p) = g.pending.player() else {
        return legal[0];
    };
    if !searched || legal.len() < 2 || g.resolving.is_some() {
        return baseline::choose(g, legal);
    }
    let cands = candidates(g, legal, cfg.max_candidates.max(1));
    if cands.len() < 2 {
        return cands[0];
    }
    let mut rng = Rng::new(seed);
    let worlds: Vec<u64> = (0..cfg.rollouts).map(|_| rng.next_u64()).collect();
    best_candidate(&cands, f64::from(cfg.rollouts), |action| {
        let mut total = 0.0;
        for &w in &worlds {
            let mut h = g.clone();
            h.determinize(p, w);
            // The real game's legal list doesn't validate an opener in a guessed world.
            total += match h.apply(action) {
                Ok(_) => playout(h, p, cfg),
                Err(_) => 0.0,
            };
        }
        total
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CardDef, Color, Keywords, RulesError, Step, Zone};
    use std::sync::Arc;

    #[test]
    fn only_a_perfect_total_can_stop_search() {
        let candidates = [Action::Keep, Action::Mulligan, Action::PassPriority];
        for (totals, ceiling, winner, evaluated) in [
            ([1.0, 1.0, 0.0], 1.0, 0, 1),
            ([0.5, 0.5, 0.0], 1.0, 0, 3),
            ([0.0, 0.5, 1.0], 1.0, 2, 3),
            ([0.0, 0.0, 0.0], 1.0, 0, 3),
            ([1.5, 2.0, 2.0], 2.0, 1, 2),
            ([1.5, 1.0, 1.5], 2.0, 0, 3),
            ([0.0, 0.0, 0.0], 0.0, 0, 1),
        ] {
            let mut scores = totals.into_iter();
            let actual = best_candidate(&candidates, ceiling, |_| scores.next().unwrap());
            assert_eq!(actual, candidates[winner]);
            assert_eq!(scores.len(), candidates.len() - evaluated);
        }
    }

    fn fixture() -> Game {
        let defs = Arc::new(vec![
            CardDef::basic_land("Plains", Color::White),
            CardDef::creature("Flasher", "{W}", 2, 2, Keywords::FLASH),
            CardDef::creature("Menace", "{W}", 3, 3, Keywords::MENACE),
        ]);
        let mut g = Game::empty(defs, 42, 0);
        for p in 0..2 {
            for _ in 0..8 {
                g.add_card(p, 1, Zone::Library);
            }
        }
        g
    }

    #[test]
    fn selected_action_must_be_legal_in_the_current_state() {
        let mut g = fixture();
        g.auto_pass = false;
        let land = Action::PlayLand(g.add_card(0, 0, Zone::Hand));
        g.start_turn(3, 0);
        while g.step != Step::Main1 {
            assert_eq!(g.apply_selected(|_, _| land), Err(RulesError::Illegal(land)));
            g.apply(Action::PassPriority).unwrap();
        }
        g.apply_selected(|_, _| land).unwrap();
        let legal = g.legal_actions();
        assert_eq!(g.apply_selected(|_, _| land), Err(RulesError::Illegal(land)));
        assert_eq!(g.legal_actions(), legal);
        assert!(g.take_events().is_empty());
        g.result = Some(Outcome::Draw);
        assert_eq!(g.apply_selected(|_, _| land), Err(RulesError::GameOver));
        assert_eq!(g.apply_priority_pass(), Err(RulesError::GameOver));
    }

    #[test]
    fn selected_combat_actions_respect_redeclaration_and_menace() {
        let mut g = fixture();
        let attacker = g.add_card(0, 2, Zone::Battlefield);
        let first = g.add_card(1, 1, Zone::Battlefield);
        let second = g.add_card(1, 1, Zone::Battlefield);
        g.start_turn(3, 0);
        let attack = Action::Attack(attacker);
        g.apply_selected(|_, _| attack).unwrap();
        assert_eq!(g.apply_selected(|_, _| attack), Err(RulesError::Illegal(attack)));
        assert_eq!(
            g.apply_priority_pass(),
            Err(RulesError::Illegal(Action::PassPriority))
        );
        g.apply(Action::FinishAttacks).unwrap();
        g.apply_selected(|_, _| Action::Block {
            blocker: first,
            attacker,
        })
        .unwrap();
        assert_eq!(
            g.apply_selected(|_, _| Action::FinishBlocks),
            Err(RulesError::Illegal(Action::FinishBlocks))
        );
        g.apply_selected(|_, _| Action::Block {
            blocker: second,
            attacker,
        })
        .unwrap();
        g.apply_selected(|_, _| Action::FinishBlocks).unwrap();
    }

    fn assert_baseline_transition(g: &mut Game) {
        let mut control = g.clone();
        let action = baseline::choose(&control, &control.legal_actions());
        assert_eq!(baseline_step(g), control.apply(action));
        assert_eq!(g.objects, control.objects);
        assert_eq!(g.players, control.players);
        assert_eq!(g.items, control.items);
        assert_eq!(g.pending, control.pending);
        assert_eq!(
            (g.turn, g.step, g.result),
            (control.turn, control.step, control.result)
        );
        assert_eq!(g.legal_actions(), control.legal_actions());
    }

    #[test]
    fn baseline_pass_replays_the_same_transition_with_castable_responses() {
        let mut g = fixture();
        g.auto_pass = false;
        for p in 0..2 {
            g.add_card(p, 0, Zone::Battlefield);
        }
        let flash = g.add_card(0, 1, Zone::Hand);
        let reply = g.add_card(1, 1, Zone::Hand);
        g.start_turn(3, 0);
        assert_eq!(g.step, Step::Upkeep);
        assert!(g.legal_actions().contains(&Action::Cast(flash)));
        assert_baseline_transition(&mut g);
        while g.step != Step::Main1 {
            g.apply(Action::PassPriority).unwrap();
        }
        assert_baseline_transition(&mut g);
        assert!(!g.items.is_empty());
        if g.pending == Pending::Priority(0) {
            assert_baseline_transition(&mut g);
        }
        assert_eq!(g.pending, Pending::Priority(1));
        assert!(g.legal_actions().contains(&Action::Cast(reply)));
        assert_baseline_transition(&mut g);
    }
}
