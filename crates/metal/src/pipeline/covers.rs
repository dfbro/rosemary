//! Whether a vertex function covers the picture with a shape: its position
//! comes from its vertices alone, so no camera has a part in it. It may
//! still read buffers for what it hands to the fragment function.

use std::collections::HashMap;

const HEADER_WORDS: usize = 5;
const OP_UNDEF: u32 = 1;
const OP_CONSTANT_TRUE: u32 = 41;
const OP_CONSTANT_NULL: u32 = 46;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_F_NEGATE: u32 = 127;
const OP_F_ADD: u32 = 129;
const OP_F_SUB: u32 = 131;
const OP_F_MUL: u32 = 133;
const DECORATION_BUILT_IN: u32 = 11;
const BUILT_IN_POSITION: u32 = 0;
const BUILT_IN_FRAG_COORD: u32 = 15;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_FUNCTION: u32 = 7;
/// Steps followed before giving up on a position.
const STEPS: usize = 512;

/// Each instruction's opcode and operands.
fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut at = HEADER_WORDS;
    std::iter::from_fn(move || {
        let header = *words.get(at)?;
        let count = (header >> 16) as usize;
        let operands = words.get(at + 1..at + count.max(1))?;
        at += count;
        (count > 0).then_some((header & 0xffff, operands))
    })
}

fn built_in(words: &[u32], wanted: u32) -> Option<u32> {
    instructions(words).find_map(|(opcode, operands)| match operands {
        [id, DECORATION_BUILT_IN, built_in] if opcode == OP_DECORATE && *built_in == wanted => {
            Some(*id)
        }
        _ => None,
    })
}

/// Whether a fragment function knows which pixel it is drawing.
pub(super) fn reads_frag_coord(fragment: &[u32]) -> bool {
    built_in(fragment, BUILT_IN_FRAG_COORD).is_some()
}

#[derive(Default)]
struct Values<'a> {
    /// What makes each value, by its id.
    made: HashMap<u32, (u32, &'a [u32])>,
    stores: Vec<(u32, u32)>,
}

pub(super) fn covers_picture(vertex: &[u32]) -> bool {
    let Some(position) = built_in(vertex, BUILT_IN_POSITION) else {
        return false;
    };
    let mut values = Values::default();
    for (opcode, operands) in instructions(vertex) {
        match (opcode, operands) {
            (OP_STORE, [pointer, value, ..]) => values.stores.push((*pointer, *value)),
            (
                OP_UNDEF
                | OP_CONSTANT_TRUE..=OP_CONSTANT_NULL
                | OP_VARIABLE
                | OP_LOAD
                | OP_VECTOR_SHUFFLE..=OP_COMPOSITE_INSERT
                | OP_F_NEGATE..=OP_F_MUL,
                [_, result, rest @ ..],
            ) => {
                values.made.insert(*result, (opcode, rest));
            }
            _ => {}
        }
    }
    values.vertices_store(position, &[], &mut { STEPS })
}

impl Values<'_> {
    /// Whether all that is stored in a variable comes from the vertices.
    fn vertices_store(&self, variable: u32, path: &[u32], steps: &mut usize) -> bool {
        let mut stores = self.stores.iter().filter(|store| store.0 == variable);
        stores.clone().next().is_some()
            && stores.all(|&(_, value)| self.vertices_make(value, path, steps))
    }

    /// Whether the part of a value at `path` comes from the vertices.
    fn vertices_make(&self, value: u32, path: &[u32], steps: &mut usize) -> bool {
        if *steps == 0 {
            return false;
        }
        *steps -= 1;
        let Some(&(opcode, operands)) = self.made.get(&value) else {
            return false;
        };
        match (opcode, operands) {
            (OP_UNDEF | OP_CONSTANT_TRUE..=OP_CONSTANT_NULL, _) => true,
            (OP_LOAD, [pointer, ..]) => match self.made.get(pointer) {
                Some((OP_VARIABLE, [STORAGE_CLASS_INPUT, ..])) => true,
                Some((OP_VARIABLE, [STORAGE_CLASS_FUNCTION, ..])) => {
                    self.vertices_store(*pointer, path, steps)
                }
                _ => false,
            },
            (OP_COMPOSITE_EXTRACT, [composite, indexes @ ..]) => {
                let path = [indexes, path].concat();
                self.vertices_make(*composite, &path, steps)
            }
            (OP_COMPOSITE_INSERT, [object, composite, indexes @ ..]) => {
                if let Some(rest) = path.strip_prefix(indexes) {
                    return self.vertices_make(*object, rest, steps);
                }
                // Part of what is asked for, or a part beside it.
                (!indexes.starts_with(path) || self.vertices_make(*object, &[], steps))
                    && self.vertices_make(*composite, path, steps)
            }
            (OP_VECTOR_SHUFFLE, [first, second, ..]) => {
                self.vertices_make(*first, &[], steps) && self.vertices_make(*second, &[], steps)
            }
            (OP_COMPOSITE_CONSTRUCT | OP_F_NEGATE | OP_F_ADD | OP_F_SUB | OP_F_MUL, operands) => {
                operands
                    .iter()
                    .all(|&operand| self.vertices_make(operand, &[], steps))
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: u32 = 10;
    const BUFFER: u32 = 11;
    const POSITION: u32 = 12;
    const LOCAL: u32 = 13;

    /// A function that loads a vertex as 20 and a buffer as 21.
    fn module(body: &[&[u32]]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 99, 0];
        let head: [&[u32]; 7] = [
            &[
                OP_DECORATE,
                POSITION,
                DECORATION_BUILT_IN,
                BUILT_IN_POSITION,
            ],
            &[OP_VARIABLE, 1, INPUT, STORAGE_CLASS_INPUT],
            &[OP_VARIABLE, 1, BUFFER, 12],
            &[OP_VARIABLE, 1, POSITION, 3],
            &[OP_VARIABLE, 1, LOCAL, STORAGE_CLASS_FUNCTION],
            &[OP_LOAD, 1, 20, INPUT],
            &[OP_LOAD, 1, 21, BUFFER],
        ];
        for instruction in head.iter().chain(body) {
            words.push((instruction.len() as u32) << 16 | instruction[0]);
            words.extend(&instruction[1..]);
        }
        words
    }

    /// Both outputs go through one struct, as compiled functions return
    /// them: `position` at 1 and a scaled coordinate at 0.
    fn returned(position: u32) -> Vec<u32> {
        module(&[
            &[OP_UNDEF, 1, 22],
            &[OP_F_MUL, 1, 23, 20, 21],
            &[OP_COMPOSITE_INSERT, 1, 24, 23, 22, 0],
            &[OP_COMPOSITE_INSERT, 1, 25, position, 24, 1],
            &[OP_COMPOSITE_EXTRACT, 1, 26, 25, 1],
            &[OP_STORE, POSITION, 26],
        ])
    }

    #[test]
    fn a_position_straight_from_the_vertices_covers_the_picture() {
        assert!(covers_picture(&returned(20)));
    }

    #[test]
    fn a_position_a_buffer_has_a_part_in_does_not() {
        assert!(!covers_picture(&returned(23)));
        assert!(!covers_picture(&returned(21)));
    }

    #[test]
    fn a_position_is_followed_through_local_variables() {
        let through = |value| {
            module(&[
                &[OP_STORE, LOCAL, value],
                &[OP_LOAD, 1, 30, LOCAL],
                &[OP_STORE, POSITION, 30],
            ])
        };
        assert!(covers_picture(&through(20)));
        assert!(!covers_picture(&through(21)));
    }

    #[test]
    fn a_function_without_a_position_covers_nothing() {
        assert!(!covers_picture(&[0x0723_0203, 0x0001_0000, 0, 1, 0]));
        assert!(!covers_picture(&module(&[])));
    }

    #[test]
    fn knows_a_fragment_function_that_reads_its_pixel() {
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 99, 0];
        assert!(!reads_frag_coord(&words));
        words.extend([
            4 << 16 | OP_DECORATE,
            5,
            DECORATION_BUILT_IN,
            BUILT_IN_FRAG_COORD,
        ]);
        assert!(reads_frag_coord(&words));
    }
}
