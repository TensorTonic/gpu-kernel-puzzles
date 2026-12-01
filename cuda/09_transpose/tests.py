from checker import Case, Out, rand

TITLE = "Matrix transpose"
SITE = "https://www.tensortonic.com/problems/cuda-matrix-transpose"

SHAPES = (
    (1, 1, "a single element"),
    (1, 7, "a row vector becomes a column"),
    (5, 3, "smaller than one block"),
    (33, 70, "wide, several blocks with ragged edges"),
    (70, 33, "tall, several blocks with ragged edges"),
)


def cases():
    for rows, cols, note in SHAPES:
        a = rand(rows, cols)
        yield Case(f"{rows} x {cols} ({note})", [a, Out(cols, rows), rows, cols], [a.T])
