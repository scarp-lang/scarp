use scarp::diagnostics::DiagnosticKind;

fn run(source: &str) -> Vec<u8> {
    let mut out = Vec::new();
    scarp::run(source, &mut out).unwrap();
    out
}

#[test]
fn concrete_user_array_fill_does_not_infer_its_argument_from_builtin_return_shape() {
    let source = r#"
        pure funcra vacant<T>()->list<T>{ return [list:<T>]; }
        pure funcra array_fill(input:list<string>, count:integer)->array<list<boolean>,1>{
            assert(list_len(input)==0);
            assert(count==1);
            return [array: [list:<boolean>]];
        }
        bind x:array<list<boolean>,1> = array_fill(vacant(), 1);
        print(x);
    "#;
    assert_eq!(run(source), b"[array: [list: <boolean>]]\n");
}

#[test]
fn generic_user_list_reverse_infers_through_its_own_declared_return_type() {
    let source = r#"
        pure funcra vacant<T>()->list<T>{ return [list:<T>]; }
        pure funcra list_reverse<T>(input:list<T>)->list<tuple<T>> {
            assert(list_len(input)==0);
            return [list:<tuple<T>>];
        }
        bind x:list<tuple<integer>> = list_reverse(vacant());
        print(x);
    "#;
    assert_eq!(run(source), b"[list: <tuple<integer>>]\n");
}

#[test]
fn source_named_map_remove_and_actual_builtin_array_fill_preserve_correct_context() {
    let source = r#"
        pure funcra blank<K:MapKey,V>()->map<K,V> { return [map:<K,V>]; }
        pure funcra vacant<T>()->list<T>{ return [list:<T>]; }
        pure funcra map_remove(input:map<integer,string>, key:integer)->map<boolean,integer> {
            assert(map_len(input)==0);
            return [map:true:key];
        }
        bind result:map<boolean,integer> = map_remove(blank(),3);
        bind builtin:array<list<string>,2> = array_fill(vacant(),2);
        print(map_get_or(result,true,0), builtin);
    "#;
    assert_eq!(
        run(source),
        b"3 [array: [list: <string>], [list: <string>]]\n"
    );
}

#[test]
fn explicit_wrong_shadowed_argument_still_reports_user_parameter_type() {
    let source = r#"
        pure funcra vacant<T>()->list<T>{ return [list:<T>]; }
        pure funcra array_fill(input:list<string>, count:integer)->array<list<boolean>,1>{
            return [array: [list:<boolean>]];
        }
        bind bad:array<list<boolean>,1> = array_fill(vacant::<boolean>(), 1);
    "#;
    let error = scarp::compile(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TypeMismatch);
    assert!(error
        .message
        .contains("expected list<string>, found list<boolean>"));
    let original = error.related[0].span;
    assert_eq!(&source[original.start..original.end], "input");
}
