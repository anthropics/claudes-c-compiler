-- Inheritance: overriding, dynamic dispatch, static dispatch, SELF_TYPE.
class Animal {
    name() : String { "animal" };
    speak() : String { "..." };
    describe() : String {
        "I am a ".concat(name()).concat(" and I say ").concat(speak())
    };
};

class Dog inherits Animal {
    name() : String { "dog" };
    speak() : String { "woof" };
};

class Puppy inherits Dog {
    speak() : String { "yip" };
};

class Main inherits IO {
    main() : Object {
        let a : Animal <- new Animal,
            d : Animal <- new Dog,       -- dynamic type Dog, static Animal
            p : Puppy <- new Puppy
        in {
            out_string(a.describe().concat("\n"));
            -- Dynamic dispatch: Dog's overrides run.
            out_string(d.describe().concat("\n"));
            out_string(p.describe().concat("\n"));
            -- Static dispatch: Animal's name() runs even on a Dog object.
            out_string("static: ".concat(d@Animal.name().concat("\n")));
            -- type_name reports the dynamic type.
            out_string("type of d: ".concat(d.type_name().concat("\n")));
        }
    };
};
