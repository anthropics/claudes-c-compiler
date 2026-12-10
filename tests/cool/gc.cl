-- GC stress test: allocate a large amount of garbage (list nodes and
-- concatenated strings that are immediately discarded) while keeping a
-- small live list whose contents are verified at the end.
-- Expected to be run with --cool-gc; output must be identical without it.

class Node {
    val : Int;
    next : Node;
    init(v : Int, n : Node) : Node { { val <- v; next <- n; self; } };
    val() : Int { val };
    next() : Node { next };
};

class Main inherits IO {
    main() : Object {
        let keep : Node <- new Node.init(0, new Node),
            sum : Int <- 0,
            i : Int <- 0,
            s : String <- ""
        in {
            -- Build the live list: values 1..10, sum 55.
            while i < 10 loop {
                i <- i + 1;
                keep <- new Node.init(i, keep);
            } pool;

            -- Garbage: 300000 discarded nodes and strings.
            i <- 0;
            while i < 300000 loop {
                let junk : Node <- new Node.init(i, new Node),
                    js : String <- "garbage-".concat("0123456789")
                in {
                    junk <- new Node.init(i + 1, junk);
                    js <- js.concat(js);
                };
                i <- i + 1;
            } pool;

            -- Verify the live list survived collection intact.
            let n : Node <- keep
            in while not isvoid n loop {
                    sum <- sum + n.val();
                    n <- n.next();
                } pool;

            out_int(sum);
            out_string("\n");
        }
    };
};
