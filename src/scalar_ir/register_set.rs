//! Fixed universe of previously checked native virtual registers.
use super::MAX_IR_REGISTERS;

#[derive(Clone, Copy)]
pub(super) struct RegisterSet([u64; MAX_IR_REGISTERS.div_ceil(64)]);

impl RegisterSet {
    pub(super) const EMPTY: Self = Self([0; MAX_IR_REGISTERS.div_ceil(64)]);

    pub(super) fn insert(&mut self, register: usize) {
        self.0[register / 64] |= 1 << (register % 64);
    }

    pub(super) fn contains(&self, register: usize) -> bool {
        self.0[register / 64] & (1 << (register % 64)) != 0
    }

    pub(super) fn intersect(&mut self, other: Self) {
        for (word, other_word) in self.0.iter_mut().zip(other.0) {
            *word &= other_word;
        }
    }

    pub(super) fn remove(&mut self, register: usize) {
        self.0[register / 64] &= !(1 << (register % 64));
    }

    pub(super) fn union(&mut self, other: Self) {
        for (word, other_word) in self.0.iter_mut().zip(other.0) {
            *word |= other_word;
        }
    }

    pub(super) fn members(self) -> impl Iterator<Item = usize> {
        self.0
            .into_iter()
            .enumerate()
            .flat_map(|(index, mut word)| {
                std::iter::from_fn(move || {
                    if word == 0 {
                        return None;
                    }
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    Some(index * 64 + bit)
                })
            })
    }

    pub(super) fn first_free(self) -> Option<usize> {
        self.0.iter().enumerate().find_map(|(index, word)| {
            (*word != u64::MAX).then_some(index * 64 + word.trailing_ones() as usize)
        })
    }
}
