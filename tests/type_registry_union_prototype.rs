use scarp::{
    native_object::{plan_x86_64_value_layout, NativeLayoutError},
    types::{
        DefinitionId, PrimitiveType as P, TypeId, TypeKind, TypeLimits, TypeRegistryBuilder,
        TypeRegistryError as Error, TypeResource,
    },
};

fn union(arena: &mut TypeRegistryBuilder, members: &[TypeId]) -> Result<TypeId, Error> {
    arena.intern(TypeKind::Union(members.into()))
}

#[test]
fn opposite_orders_and_duplicates_intern_one_identity() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let integer = P::Integer.id();
    let string = P::String.id();
    let first = union(&mut arena, &[string, integer, string]).unwrap();
    assert_eq!(union(&mut arena, &[integer, string]).unwrap(), first);
    assert_eq!(arena.component_count(), 2);
    assert_eq!(
        arena.finish().get(first),
        Some(&TypeKind::Union([integer, string].into()))
    );
}

#[test]
fn nested_joins_flatten_and_hold_no_nested_union_handles() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let integer = P::Integer.id();
    let boolean = P::Boolean.id();
    let string = P::String.id();
    let left = union(&mut arena, &[boolean, integer]).unwrap();
    let right = union(&mut arena, &[string, boolean]).unwrap();
    let nested = union(&mut arena, &[left, right, integer]).unwrap();
    assert_eq!(
        union(&mut arena, &[string, integer, boolean]).unwrap(),
        nested
    );
    let registry = arena.finish();
    assert_eq!(registry.depth(nested), Some(2));
    assert_eq!(
        registry.get(nested),
        Some(&TypeKind::Union([integer, boolean, string].into()))
    );
}

#[test]
fn homogeneous_join_returns_original_type_without_spending_budget() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits {
        max_types: P::ALL.len(),
        max_arity: 0,
        max_components: 0,
        ..TypeLimits::default()
    })
    .unwrap();
    let integer = P::Integer.id();
    assert_eq!(union(&mut arena, &[integer, integer]), Ok(integer));
    assert_eq!(arena.len(), P::ALL.len());
    assert_eq!(arena.component_count(), 0);
}

#[test]
fn distinct_nominal_declarations_survive_equal_field_shapes() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let record = |module| TypeKind::Record {
        definition: DefinitionId {
            module,
            declaration: 0,
        },
        fields: [P::Integer.id()].into(),
    };
    let left = arena.intern(record(0)).unwrap();
    let right = arena.intern(record(1)).unwrap();
    let joined = union(&mut arena, &[right, left]).unwrap();
    assert_eq!(
        arena.finish().get(joined),
        Some(&TypeKind::Union([left, right].into()))
    );
}

#[test]
fn foreign_union_handle_is_not_dereferenced_or_admitted() {
    let mut first = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let mut second = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let foreign = union(&mut first, &[P::Integer.id(), P::Float.id()]).unwrap();
    let local = union(&mut second, &[P::Integer.id(), P::Float.id()]).unwrap();
    assert_eq!(foreign.index(), local.index());
    assert_eq!(
        union(&mut second, &[foreign, local]),
        Err(Error::UnknownType(foreign))
    );
    assert_eq!(second.component_count(), 2);
}

#[test]
fn empty_and_unit_unions_are_rejected_without_retaining_nodes() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    assert_eq!(union(&mut arena, &[]), Err(Error::EmptyUnion));
    assert_eq!(
        union(&mut arena, &[P::Integer.id(), P::Unit.id()]),
        Err(Error::UnitUnionMember)
    );
    assert_eq!(arena.len(), P::ALL.len());
    assert_eq!(arena.component_count(), 0);
}

#[test]
fn normalized_members_obey_configured_arity() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits {
        max_arity: 2,
        ..TypeLimits::default()
    })
    .unwrap();
    let pair = union(&mut arena, &[P::Boolean.id(), P::String.id()]).unwrap();
    assert_eq!(
        union(&mut arena, &[pair, P::Integer.id()]),
        Err(Error::Limit {
            resource: TypeResource::Arity,
            limit: 2,
        })
    );
    assert_eq!(arena.component_count(), 2);
}

#[test]
fn union_components_count_once_and_failed_admission_is_atomic() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits {
        max_components: 2,
        ..TypeLimits::default()
    })
    .unwrap();
    let pair = union(&mut arena, &[P::Integer.id(), P::Boolean.id()]).unwrap();
    assert_eq!(
        union(&mut arena, &[P::Boolean.id(), P::Integer.id()]),
        Ok(pair)
    );
    assert_eq!(
        union(&mut arena, &[pair, P::String.id()]),
        Err(Error::Limit {
            resource: TypeResource::Components,
            limit: 2,
        })
    );
    assert_eq!(arena.component_count(), 2);
    assert_eq!(arena.len(), P::ALL.len() + 1);
}

#[test]
fn union_depth_is_one_plus_the_deepest_alternative() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits {
        max_depth: 2,
        ..TypeLimits::default()
    })
    .unwrap();
    let tuple = arena
        .intern(TypeKind::Tuple([P::Integer.id()].into()))
        .unwrap();
    assert_eq!(
        union(&mut arena, &[tuple, P::String.id()]),
        Err(Error::Limit {
            resource: TypeResource::Depth,
            limit: 2,
        })
    );
    assert_eq!(arena.component_count(), 1);
}

#[test]
fn native_layout_does_not_treat_union_as_tagged_variant_or_scalar() {
    let mut arena = TypeRegistryBuilder::new(TypeLimits::default()).unwrap();
    let joined = union(&mut arena, &[P::Boolean.id(), P::Integer.id()]).unwrap();
    let array = arena
        .intern(TypeKind::Sequence {
            element: joined,
            length: Some(1),
        })
        .unwrap();
    let registry = arena.finish();
    for root in [joined, array] {
        assert_eq!(
            plan_x86_64_value_layout(&registry, root),
            Err(NativeLayoutError::UnsupportedType(joined))
        );
    }
}
