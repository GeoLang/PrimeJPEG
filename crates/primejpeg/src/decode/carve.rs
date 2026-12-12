//! Short lists carved out of blocks of memory that many of them share. A tile's tables are
//! thousands of lists of a few items each: one allocation for a block of them costs far less
//! than one for every list, and far less again to give back.

use std::fmt;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Room for `cap` items, the first `used` of them written; the memory of a `Vec` of that
/// capacity, which gives it back.
struct Block<T> {
    mem: NonNull<T>,
    cap: usize,
    used: AtomicUsize,
}

// SAFETY: a block owns its items as a `Vec` would, and hands no reference to them out: the
// lists carved from it do, each to its own items.
unsafe impl<T: Send> Send for Block<T> {}
// SAFETY: as above; through a shared block only `used` is read.
unsafe impl<T: Send> Sync for Block<T> {}

impl<T> Block<T> {
    fn new(cap: usize) -> Self {
        let mut v = ManuallyDrop::new(Vec::with_capacity(cap));
        Block {
            mem: NonNull::new(v.as_mut_ptr()).expect("a vector's pointer"),
            cap: v.capacity(),
            used: AtomicUsize::new(0),
        }
    }

    /// The items as the vector they were allocated as.
    fn vec(&mut self) -> ManuallyDrop<Vec<T>> {
        // SAFETY: the memory is a vector's of `cap` items, the first `used` of them written.
        ManuallyDrop::new(unsafe {
            Vec::from_raw_parts(self.mem.as_ptr(), *self.used.get_mut(), self.cap)
        })
    }

    fn clear(&mut self) {
        self.vec().clear();
        *self.used.get_mut() = 0;
    }
}

impl<T> Drop for Block<T> {
    fn drop(&mut self) {
        drop(ManuallyDrop::into_inner(self.vec()));
    }
}

/// A list of items carved out of a shared block, or of none when it is empty.
pub struct Carved<T> {
    at: NonNull<T>,
    len: usize,
    /// Keeps the block, and so the items, while the list is held.
    _home: Option<Arc<Block<T>>>,
}

// SAFETY: a list holds its items as a `Vec` would; the block it shares only keeps their
// memory, and is dropped, with all of its items, wherever its last list is.
unsafe impl<T: Send> Send for Carved<T> {}
// SAFETY: a shared list hands out shared references to its own items only.
unsafe impl<T: Sync> Sync for Carved<T> {}

impl<T> Default for Carved<T> {
    fn default() -> Self {
        Carved {
            at: NonNull::dangling(),
            len: 0,
            _home: None,
        }
    }
}

impl<T> Deref for Carved<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: `len` items from `at` were written when the list was carved, and no other
        // list covers them; an empty list points nowhere but reads nothing.
        unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for Carved<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, and the list is borrowed whole.
        unsafe { std::slice::from_raw_parts_mut(self.at.as_ptr(), self.len) }
    }
}

impl<T> From<Vec<T>> for Carved<T> {
    fn from(v: Vec<T>) -> Self {
        if v.is_empty() {
            return Carved::default();
        }
        let mut v = ManuallyDrop::new(v);
        let block = Arc::new(Block {
            mem: NonNull::new(v.as_mut_ptr()).expect("a vector's pointer"),
            cap: v.capacity(),
            used: AtomicUsize::new(v.len()),
        });
        Carved {
            at: block.mem,
            len: v.len(),
            _home: Some(block),
        }
    }
}

impl<T: Clone> Clone for Carved<T> {
    fn clone(&self) -> Self {
        Carver::default().carve(self.len, |i| self[i].clone())
    }
}

impl<T: fmt::Debug> fmt::Debug for Carved<T> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a, T> IntoIterator for &'a Carved<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Carved<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

/// The items of a list taken out of it, leaving defaults in their place.
#[derive(Debug)]
pub struct IntoIter<T> {
    list: Carved<T>,
    next: usize,
}

impl<T: Default> Iterator for IntoIter<T> {
    type Item = T;
    fn next(&mut self) -> Option<T> {
        let item = self.list.get_mut(self.next).map(std::mem::take);
        self.next += item.is_some() as usize;
        item
    }
}

impl<T: Default> IntoIterator for Carved<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    fn into_iter(self) -> IntoIter<T> {
        IntoIter {
            list: self,
            next: 0,
        }
    }
}

/// Carves lists out of a block it keeps, and takes blocks again once no list points into
/// them, so that the next tile's tables reuse the last ones' memory.
pub(crate) struct Carver<T> {
    block: Option<Arc<Block<T>>>,
    /// Blocks filled before, kept while they hold no more than [`KEPT`] bytes in all.
    kept: Vec<Arc<Block<T>>>,
    /// Items of the next block.
    size: usize,
}

impl<T> Default for Carver<T> {
    fn default() -> Self {
        Carver {
            block: None,
            kept: Vec::new(),
            size: 0,
        }
    }
}

/// Bytes of a block, at least and at most: larger lists get blocks of their own.
const LEAST: usize = 4 << 10;
const MOST: usize = 64 << 10;

/// Bytes of blocks filled before that a carver keeps for reuse.
const KEPT: usize = 256 << 10;

impl<T> Carver<T> {
    /// A list of `n` items, item `i` made by `item(i)`.
    pub(crate) fn carve(&mut self, n: usize, mut item: impl FnMut(usize) -> T) -> Carved<T> {
        if n == 0 {
            return Carved::default();
        }
        let one = size_of::<T>().max(1);
        let most = (MOST / one).max(1);
        if let Some(b) = self.block.as_mut().and_then(Arc::get_mut) {
            b.clear();
        }
        let room = |b: &Arc<Block<T>>| b.cap - b.used.load(Relaxed) >= n;
        let block = match &self.block {
            Some(b) if room(b) => b.clone(),
            _ if n > most => Arc::new(Block::new(n)),
            _ => {
                if let Some(b) = self.block.take() {
                    let held: usize = self.kept.iter().map(|k| k.cap * one).sum();
                    if held + b.cap * one <= KEPT {
                        self.kept.push(b);
                    }
                }
                let free = self.kept.iter_mut().position(|k| {
                    Arc::get_mut(k).is_some_and(|k| {
                        k.clear();
                        k.cap >= n
                    })
                });
                let b = match free {
                    Some(i) => self.kept.swap_remove(i),
                    None => {
                        self.size = (2 * self.size).clamp(LEAST / one, most).max(n);
                        Arc::new(Block::new(self.size))
                    }
                };
                self.block = Some(b.clone());
                b
            }
        };
        let at = block.used.load(Relaxed);
        // SAFETY: the block has room for `n` items from `at`.
        let first = unsafe { block.mem.as_ptr().add(at) };
        for i in 0..n {
            let v = item(i);
            // SAFETY: item `i` is in that room, which no list covers and only this carver
            // writes; `used` counts it once it is written, so that an item that panics
            // leaves the block whole.
            unsafe { first.add(i).write(v) };
            block.used.store(at + i + 1, Relaxed);
        }
        Carved {
            at: NonNull::new(first).expect("a block's pointer"),
            len: n,
            _home: Some(block),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_keep_their_items_and_blocks_come_back() {
        let mut c = Carver::default();
        let mut lists: Vec<Carved<String>> = (0..500)
            .map(|k| c.carve(k % 7, |i| format!("{k}.{i}")))
            .collect();
        lists[3][1].push('!');
        for (k, l) in lists.iter().enumerate() {
            for (i, s) in l.iter().enumerate() {
                let want = format!("{k}.{i}") + if (k, i) == (3, 1) { "!" } else { "" };
                assert_eq!(*s, want);
            }
        }
        let copy = lists[13].clone();
        let taken: Vec<String> = lists.swap_remove(13).into_iter().collect();
        assert_eq!(taken, copy.to_vec());
        let first = c.block.as_ref().map(|b| b.mem);
        drop(lists);
        drop(copy);
        let again = c.carve(2, |i| i.to_string());
        assert_eq!(again.to_vec(), ["0", "1"]);
        assert_eq!(c.block.as_ref().map(|b| b.mem), first);
        let big = c.carve(MOST, |i| i.to_string());
        assert_eq!(big[MOST - 1], (MOST - 1).to_string());
    }
}
