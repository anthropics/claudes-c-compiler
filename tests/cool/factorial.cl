-- Recursion and arithmetic: print 6! = 720, plus a while-loop sum.
class Math {
    fact(n : Int) : Int {
        if n <= 1 then 1 else n * fact(n - 1) fi
    };

    sum_to(n : Int) : Int {
        let total : Int <- 0, i : Int <- 1 in {
            while i <= n loop {
                total <- total + i;
                i <- i + 1;
            } pool;
            total;
        }
    };
};

class Main inherits IO {
    main() : Object {
        let m : Math <- new Math in {
            out_string("6! = ");
            out_int(m.fact(6));
            out_string("\nsum 1..10 = ");
            out_int(m.sum_to(10));
            out_string("\n");
        }
    };
};
