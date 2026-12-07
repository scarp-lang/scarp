//! Deterministic parameter-name lookup shared by call binding and inference.
use super::ParameterInfo;
use crate::ast::CallArgument;

const INDEX_MIN_PARAMETERS: usize = 64;
const INDEX_MIN_NAMED_ARGUMENTS: usize = 32;

pub(super) struct CallParameterLookup<'a> {
    parameters: &'a [ParameterInfo],
    by_name: Option<Vec<(&'a str, usize)>>,
}

impl<'a> CallParameterLookup<'a> {
    pub(super) fn new(parameters: &'a [ParameterInfo], arguments: &[CallArgument]) -> Self {
        // Small signatures, positional calls, and sparse named calls on
        // wide signatures avoid allocating and sorting a lookup table.
        let index_needed = parameters.len() >= INDEX_MIN_PARAMETERS
            && arguments.len() >= INDEX_MIN_NAMED_ARGUMENTS
            && arguments
                .iter()
                .filter(|argument| argument.label.is_some())
                .nth(INDEX_MIN_NAMED_ARGUMENTS - 1)
                .is_some();
        let by_name = index_needed.then(|| {
            let mut entries: Vec<_> = parameters
                .iter()
                .enumerate()
                .map(|(index, parameter)| (parameter.name.as_str(), index))
                .collect();
            // Prepasses may inspect a signature before rejecting duplicate
            // declarations. Original index breaks name ties so both paths
            // pick the same first declaration even in malformed source.
            entries.sort_unstable();
            entries
        });
        Self {
            parameters,
            by_name,
        }
    }

    pub(super) fn named(&self, label: &str) -> Option<usize> {
        if let Some(entries) = &self.by_name {
            let index = entries.partition_point(|&(name, _)| name < label);
            entries
                .get(index)
                .filter(|&&(name, _)| name == label)
                .map(|&(_, slot)| slot)
        } else {
            self.parameters
                .iter()
                .position(|parameter| parameter.name == label)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{diagnostics::Span, value::ValueType};

    #[test]
    fn indexed_lookup_preserves_first_duplicate_and_missing_names() {
        let parameters: Vec<_> = (0..INDEX_MIN_PARAMETERS + 3)
            .map(|index| ParameterInfo {
                name: format!("p{:02}", index % 19),
                kind: ValueType::Integer.into(),
                span: Span::new(index, index + 1),
                default: None,
            })
            .collect();
        let named = CallArgument {
            label: Some(("p11".into(), Span::default())),
            expression: 0,
        };
        let heavy = vec![named.clone(); INDEX_MIN_NAMED_ARGUMENTS];
        let sparse = vec![named; INDEX_MIN_NAMED_ARGUMENTS - 1];
        let indexed = CallParameterLookup::new(&parameters, &heavy);
        let linear = CallParameterLookup::new(&parameters, &sparse);
        assert!(indexed.by_name.is_some());
        assert!(linear.by_name.is_none());
        for label in (0..25).map(|index| format!("p{index:02}")) {
            let expected = parameters
                .iter()
                .position(|parameter| parameter.name == label);
            assert_eq!(indexed.named(&label), expected);
            assert_eq!(linear.named(&label), expected);
        }
        assert_eq!(indexed.named("p11"), Some(11));
        assert_eq!(indexed.named(""), None);
        assert_eq!(indexed.named("p99"), None);
    }

    #[test]
    fn indexing_requires_both_width_and_named_density() {
        let wide = vec![
            ParameterInfo {
                name: "n".into(),
                kind: ValueType::Integer.into(),
                span: Span::default(),
                default: None,
            };
            INDEX_MIN_PARAMETERS
        ];
        let positional = vec![
            CallArgument {
                label: None,
                expression: 0
            };
            INDEX_MIN_NAMED_ARGUMENTS * 3
        ];
        let named = vec![
            CallArgument {
                label: Some(("n".into(), Span::default())),
                expression: 0
            };
            INDEX_MIN_NAMED_ARGUMENTS
        ];
        assert!(CallParameterLookup::new(&wide, &positional)
            .by_name
            .is_none());
        assert!(
            CallParameterLookup::new(&wide[..INDEX_MIN_PARAMETERS - 1], &named)
                .by_name
                .is_none()
        );
        assert!(CallParameterLookup::new(&wide, &named).by_name.is_some());
    }
}
