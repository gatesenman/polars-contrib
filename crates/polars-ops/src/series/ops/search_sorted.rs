use polars_core::chunked_array::ops::search_sorted::{
    SearchSortedSide, binary_search_ca, search_sorted_numeric,
};
use polars_core::prelude::row_encode::_get_rows_encoded_ca;
use polars_core::prelude::*;
use polars_core::with_match_physical_numeric_polars_type;

pub fn search_sorted(
    s: &Series,
    search_values: &Series,
    side: SearchSortedSide,
    descending: bool,
) -> PolarsResult<IdxCa> {
    let original_dtype = s.dtype();
    polars_ensure!(
        original_dtype == search_values.dtype(),
        op = "search_sorted",
        original_dtype,
        search_values.dtype()
    );

    if s.dtype().is_categorical() {
        return search_sorted(
            &s.cast(&DataType::String).unwrap(),
            &search_values.cast(&DataType::String)?,
            side,
            descending,
        );
    }

    // Kept for nested dtypes that contain a categorical: `to_physical_repr` drops the
    // categorical mapping, and without it row encoding orders categoricals by their
    // physical codes instead of by their strings, which is the order `sort` uses (#31552).
    let logical_s = s;
    let logical_search_values = search_values;

    let s = s.to_physical_repr();
    let search_values = search_values.to_physical_repr();
    let phys_dtype = s.dtype();

    match phys_dtype {
        DataType::String => {
            let ca = s.str().unwrap();
            let ca = ca.as_binary();
            let search_values = search_values.str()?;
            let search_values = search_values.as_binary();
            let idx = binary_search_ca(&ca, search_values.iter(), side, descending);
            Ok(IdxCa::new_vec(s.name().clone(), idx))
        },
        DataType::Boolean => {
            let ca = s.bool().unwrap();
            let search_values = search_values.bool()?;

            let mut none_pos = None;
            let mut false_pos = None;
            let mut true_pos = None;
            let idxs = search_values
                .iter()
                .map(|v| {
                    let cache = match v {
                        None => &mut none_pos,
                        Some(false) => &mut false_pos,
                        Some(true) => &mut true_pos,
                    };
                    *cache.get_or_insert_with(|| {
                        binary_search_ca(ca, [v].into_iter(), side, descending)[0]
                    })
                })
                .collect();
            Ok(IdxCa::new_vec(s.name().clone(), idxs))
        },
        DataType::Binary => {
            let ca = s.binary().unwrap();

            let idx = match search_values.dtype() {
                DataType::BinaryOffset => {
                    let search_values = search_values.binary_offset().unwrap();
                    binary_search_ca(ca, search_values.iter(), side, descending)
                },
                DataType::Binary => {
                    let search_values = search_values.binary().unwrap();
                    binary_search_ca(ca, search_values.iter(), side, descending)
                },
                _ => unreachable!(),
            };

            Ok(IdxCa::new_vec(s.name().clone(), idx))
        },
        DataType::BinaryOffset => {
            let ca = s.binary_offset().unwrap();
            let search_values = search_values.binary_offset().unwrap();
            let idx = binary_search_ca(ca, search_values.iter(), side, descending);
            Ok(IdxCa::new_vec(s.name().clone(), idx))
        },
        dt if dt.is_primitive_numeric() => {
            let idx = with_match_physical_numeric_polars_type!(s.dtype(), |$T| {
                let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
                let search_values: &ChunkedArray<$T> = search_values.as_ref().as_ref().as_ref();
                search_sorted_numeric(ca, search_values, side, descending)
            });
            Ok(IdxCa::new_vec(s.name().clone(), idx))
        },
        dt if dt.is_nested() => {
            let (s, search_values): (&Series, &Series) = if original_dtype.contains_categoricals() {
                (logical_s, logical_search_values)
            } else {
                (&s, &search_values)
            };
            let ca = _get_rows_encoded_ca(
                "".into(),
                &[s.clone().into_column()],
                &[descending],
                &[false],
                true,
            )?;
            let search_values = _get_rows_encoded_ca(
                "".into(),
                &[search_values.clone().into_column()],
                &[descending],
                &[false],
                true,
            )?;
            let idx = binary_search_ca(&ca, search_values.iter(), side, false);
            Ok(IdxCa::new_vec(s.name().clone(), idx))
        },
        _ => polars_bail!(opq = search_sorted, original_dtype),
    }
}

#[cfg(all(
    test,
    feature = "dtype-categorical",
    feature = "dtype-struct",
    feature = "dtype-array"
))]
mod tests {
    use polars_core::chunked_array::builder::{
        AnonymousOwnedListBuilder, CategoricalChunkedBuilder,
    };

    use super::*;

    /// A `Categorical` series holding `values`, where the categories "c", "b", "a" are
    /// registered in that order, so the physical codes do not follow the string order.
    fn categorical(values: &[&str]) -> Series {
        let cats = Categories::new(
            "search_sorted_nested_test".into(),
            PlSmallStr::EMPTY,
            CategoricalPhysical::U32,
        );
        let dtype = DataType::Categorical(cats.clone(), cats.mapping());
        let mut builder =
            CategoricalChunkedBuilder::<Categorical32Type>::new(PlSmallStr::EMPTY, dtype);
        for v in ["c", "b", "a"] {
            builder.append_str(v).unwrap();
        }
        for v in values {
            builder.append_str(v).unwrap();
        }
        // Drop the three registration rows.
        builder.finish().into_series().slice((3i64, usize::MAX))
    }

    fn list_of(values: &Series) -> Series {
        let mut builder = AnonymousOwnedListBuilder::new(
            PlSmallStr::EMPTY,
            values.len(),
            Some(values.dtype().clone()),
        );
        for i in 0..values.len() {
            builder
                .append_series(&values.slice((i as i64, 1usize)))
                .unwrap();
        }
        builder.finish().into_series()
    }

    fn struct_of(values: &Series) -> Series {
        let field = values.clone().with_name("x".into());
        StructChunked::from_series(PlSmallStr::EMPTY, values.len(), [&field].into_iter())
            .unwrap()
            .into_series()
    }

    fn array_of(values: &Series) -> Series {
        ArrayChunked::from_aligned_values(
            PlSmallStr::EMPTY,
            values.dtype(),
            1,
            values.chunks().to_vec(),
            values.len(),
        )
        .into_series()
    }

    fn idx(s: &IdxCa) -> Vec<Option<IdxSize>> {
        s.iter().collect()
    }

    #[test]
    fn nested_categorical_search_sorted_follows_string_order() {
        let cats = categorical(&["a", "b", "b", "c"]);
        let strings = Series::new(PlSmallStr::EMPTY, ["a", "b", "b", "c"]);
        let cat_needles = categorical(&["b", "a", "c", "d"]);
        let str_needles = Series::new(PlSmallStr::EMPTY, ["b", "a", "c", "d"]);

        for nest in [list_of as fn(&Series) -> Series, struct_of, array_of] {
            let s = nest(&cats);
            let expected = nest(&strings);
            let needles = nest(&cat_needles);
            let expected_needles = nest(&str_needles);
            for side in [
                SearchSortedSide::Any,
                SearchSortedSide::Left,
                SearchSortedSide::Right,
            ] {
                for descending in [false, true] {
                    let (s, expected, needles, expected_needles) = if descending {
                        (
                            s.reverse(),
                            expected.reverse(),
                            needles.reverse(),
                            expected_needles.reverse(),
                        )
                    } else {
                        (
                            s.clone(),
                            expected.clone(),
                            needles.clone(),
                            expected_needles.clone(),
                        )
                    };
                    let got = search_sorted(&s, &needles, side, descending).unwrap();
                    let want =
                        search_sorted(&expected, &expected_needles, side, descending).unwrap();
                    assert_eq!(
                        idx(&got),
                        idx(&want),
                        "side={side:?} descending={descending} dtype={:?}",
                        s.dtype()
                    );
                    // Searching the sorted series itself.
                    let got = search_sorted(&s, &s, side, descending).unwrap();
                    let want = search_sorted(&expected, &expected, side, descending).unwrap();
                    assert_eq!(idx(&got), idx(&want));
                }
            }
        }
    }
}
