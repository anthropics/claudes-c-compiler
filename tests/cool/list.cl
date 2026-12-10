-- A small linked list of Ints, exercising let/case/new/isvoid/copy and
-- recursion over an Object-typed list with case-based deconstruction.
class List {
    is_empty() : Bool { true };
    head() : Int { 0 };
    tail() : List { self };
    sum() : Int { 0 };
    length() : Int { 0 };
};

class Cons inherits List {
    car : Int;
    cdr : List;
    init(h : Int, t : List) : Cons {
        {
            car <- h;
            cdr <- t;
            self;
        }
    };
    is_empty() : Bool { false };
    head() : Int { car };
    tail() : List { cdr };
    sum() : Int { car + cdr.sum() };
    length() : Int { 1 + cdr.length() };
};

class Nil inherits List { };

class Main inherits IO {
    classify(x : Object) : String {
        case x of
            i : Int => "int";
            s : String => "string";
            l : List => "list";
            o : Object => "object";
        esac
    };

    main() : Object {
        let xs : List <- new Cons.init(10,
                        new Cons.init(20,
                        new Cons.init(12, new Nil)))
        in {
            out_string("sum = ");
            out_int(xs.sum());
            out_string("\nlength = ");
            out_int(xs.length());
            out_string("\nhead = ");
            out_int(xs.head());
            out_string("\nempty? ");
            out_bool(xs.is_empty());
            out_string("\nclassify xs: ".concat(classify(xs)));
            out_string("\nclassify 42: ".concat(classify(42)));
            out_string("\nclassify \"hi\": ".concat(classify("hi")));
            let nothing : List in
                out_string("\nisvoid nothing: "
                    .concat(if isvoid nothing then "yes\n" else "no\n" fi));
        }
    };
};
