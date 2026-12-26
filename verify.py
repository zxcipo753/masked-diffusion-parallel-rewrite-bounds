#!/usr/bin/env python3
"""Finite checks for Information Bounds for Parallel Permutation Sampling.

Python 3.8+ with only the standard library. The asymptotic proofs are analytic.
The last check uses de-identified counts and table summaries, not model weights.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
from math import (comb, exp, factorial, fsum, isclose, lgamma, log, log1p, log2,
                  prod, sqrt)


def balanced(n, k):
    """Largest product with k positive parts and total at most n."""
    if k == 0:
        return 1
    if k > n:
        return 0
    q, r = divmod(n, k)
    return q ** (k - r) * (q + 1) ** r


def best(n):
    return max(balanced(n, k) for k in range(n + 1))


def check_four():
    """Exhaust every nonempty first-row support multiset up to row order."""
    masks = sorted(range(1, 16), key=lambda m: bin(m).count("1"))
    size = {m: bin(m).count("1") for m in masks}
    bound, checked = 1, 0
    for g in range(1, 5):
        for rows in combinations_with_replacement(masks, g):
            # The fewest distinct draft symbols equal the hitting number.
            t = next(size[m] for m in masks if all(row & m for row in rows))
            if g - t <= 1:
                bound = max(bound, prod(size[row] for row in rows))
            checked += 1
    assert checked == comb(19, 4) - 1 and bound == 18

    first = list(product((0, 1, 2), (0, 1, 3), (2, 3)))
    second = list(product((0, 1), (0, 1, 2)))
    drafts = first + second
    assignment = (3, 15, 18, 5, 4, 0, 10, 9, 22, 7, 11, 8,
                  12, 1, 14, 13, 17, 16, 21, 6, 19, 2, 23, 20)
    assert sorted(assignment) == list(range(24))
    assert (len(first), len(second)) == (bound, 24 - bound)
    outputs = list(permutations(range(4)))
    plan_a = []
    for x, index in zip(outputs, assignment):
        draft = drafts[index]
        assert sum(a != b for a, b in zip(x, draft)) <= 1
        if index < len(first):
            plan_a.append(x)
        assert (F(3, 4) / len(first) if index < 18 else F(1, 4) / len(second)) == F(1, 24)

    # Uniform relabeling of the largest rectangle realizes the information cost.
    masses = Counter(tuple(p[v] for v in x) for p in outputs for x in plan_a)
    assert set(masses) == set(outputs) and set(masses.values()) == {18}
    cap = F(bound, factorial(4))
    assert 1 / cap == F(4, 3) and 1 - cap == F(1, 4)
    # Compare fourth powers of 2^C, 2^G and 2^J by integer arithmetic.
    assert (1 / cap) ** 4 < (1 / cap) ** 3 / (1 - cap) < 2 ** 4
    print("Four slots: 3875 rectangles, support 18, C=log2(4/3), G=h(1/4), J=1")


def intersecting_families(k):
    """All distinct k-columns meeting pairwise in k-1 rows.

    Fix one column by symmetry. Repeated columns affect incidences but not
    the shape classification. Rows can be padded to ten for this check.
    """
    root = frozenset(range(k))
    others = [frozenset(c) for c in combinations(range(10), k)
              if len(root.intersection(c)) == k - 1]

    def visit(family, candidates):
        yield family
        for i, col in enumerate(candidates):
            rest = [c for c in candidates[i+1:] if len(c & col) == k - 1]
            yield from visit(family + (col,), rest)

    yield from visit((root,), others)


def parts(total, k):
    """Weak compositions, including components equal to zero."""
    if k == 1:
        yield (total,)
    else:
        for i in range(total + 1):
            for tail in parts(total - i, k - 1):
                yield (i,) + tail


def check_ten():
    """Verify the shape cases, all numerical upper bounds and attaining plans."""
    assert [min(factorial(10), 10 ** (2*e) *
                max(balanced(10, j) for j in range(11 - 2*e)))
            for e in range(3)] == [36, 3600, 360000]

    # Cross-check balancing against the independent integer-break recursion.
    opt = [1]
    for n in range(1, 21):
        opt.append(max(i * opt[n-i] for i in range(1, n+1)))
        assert opt[n] == best(n)
    assert opt[10] == 36 and opt[20] == 1458
    for family in intersecting_families(2):
        assert frozenset.intersection(*family) or len(frozenset.union(*family)) == 3
    triangle = max(balanced(20-2*d, 3)*opt[d] for d in range(11))
    assert triangle == 300
    one = max(10*opt[10], triangle)
    assert one == 360

    edges = [frozenset(s) for s in combinations(range(10), 2)]
    for family in intersecting_families(3):
        if len(frozenset.union(*family)) > 4:
            pair = frozenset.intersection(*family)
            assert len(pair) == 2
            for edge in edges:
                if all(edge & t for t in family):
                    assert edge & pair

    slack = max(balanced(29-2*d, 4)*opt[d] for d in range(11))
    assert slack == 3240 and balanced(30, 4) == 3136
    # At exact incidence equality, miss[i] counts triples omitting row i
    # and mixed[i] counts mixed edges meeting it. A disjoint edge and
    # triple are forbidden. Enumerate all such count vectors as a second
    # check independent of the row-deletion argument.
    tight = 0
    for d in range(10):
        for miss in parts(10-d, 4):
            for mixed in parts(d, 4):
                if any(x*y for x, y in zip(miss, mixed)):
                    continue
                core = prod(10-d-x+y for x, y in zip(miss, mixed))
                tight = max(tight, core*opt[d])
    assert tight == 3136
    two = max(opt[20], 10**3, 100*opt[10], slack, tight, 10*one)
    assert two == 3600

    for e, bound in enumerate((opt[10], one, two)):
        words = set()
        for head in product(range(3), range(3, 6), range(6, 10)):
            tails = permutations(sorted(set(range(10)) - set(head)))
            for index, digits in enumerate(product(range(10), repeat=e)):
                assert index == sum(d*10**i for i, d in enumerate(reversed(digits)))
                out = head + next(tails)
                assert sorted(out) == list(range(10))
                assert sum(a != b for a, b in zip(head + digits, out)) <= e
                words.add(out)
        assert len(words) == bound == 36 * 10**e
        assert F(factorial(10), bound) == (100800, 10080, 1008)[e]
    print("Ten slots: exact supports 36, 360, 3600 for budgets 0, 1, 2")


SCHEDULES = {2: (6,), 3: (4, 4), 4: (3, 3, 4)}


def repair(word, e, final=False):
    """Plan the deterministic repairs and return the resulting unused pool."""
    seen, repeats = set(), []
    for j, value in enumerate(word):
        if value in seen:
            repeats.append(j)
        seen.add(value)
    missing = sorted(set(range(10)) - seen)
    old = list(word)
    count = min(e, len(repeats))
    for j, value in zip(repeats[:count], missing):
        old[j] = value
    available = tuple(missing[count:])
    if final:
        old.extend(available[:10-len(old)])
    return tuple(old), available


def menus(word, e, m):
    old, pool = repair(word, e)
    assert len(pool) >= m and len(pool) >= 4
    options = [pool[:3]]
    for j in range(1, m):
        options.append((pool[0], pool[j], pool[1 + j % (len(pool)-1)]))
    assert all(len(set(row)) == 3 for row in options)
    return old, options


def check_menus():
    # For each cell: valid leaves, distinct valid outputs under uniform choices.
    targets = {2: ((34, 34), (265, 104), (577, 117)),
               3: ((256, 256), (4132, 799), (6462, 648)),
               4: ((800, 800), (36755, 2932), (58320, 2160))}
    entropies = {}
    for r, sizes in SCHEDULES.items():
        for e in range(3):
            # Test the positive and negative paths with explicit menu indices.
            for bad in (False, True):
                word = ()
                for t, m in enumerate(sizes):
                    old, choices = menus(word, e, m)
                    fail_here = bad and t == len(sizes)-1
                    values = tuple(row[0 if j == 0 or fail_here else 1]
                                   for j, row in enumerate(choices))
                    if fail_here:
                        assert len(set(values)) == 1 and m-1 > e
                    else:
                        assert len(set(old + values)) == len(old) + m
                    word = old + values
                out, _ = repair(word, e, final=True)
                assert len(out) == 10 and (len(set(out)) == 10) == (not bad)

            # Counts, not floating path products. Merge equal output words.
            layer = Counter({(): 1})
            for m in sizes:
                after = Counter()
                for word, weight in layer.items():
                    old, choices = menus(word, e, m)
                    for new in product(*choices):
                        after[old + new] += weight
                layer = after
            total = 3 ** sum(sizes)
            assert sum(layer.values()) == total
            valid = Counter()
            for word, weight in layer.items():
                out, _ = repair(word, e, final=True)
                assert len(out) == 10
                if len(set(out)) == 10:
                    valid[out] += weight
            mass = sum(valid.values())
            assert (mass, len(valid)) == targets[r][e] and 0 < mass < total
            collision = F(sum(k*k for k in valid.values()), mass*mass)
            assert F(1, factorial(10)) <= collision <= 1
            entropies[r, e] = -log2(collision)
    assert F(targets[2][1][0], 3**6) == F(265, 729)
    assert F(targets[3][2][0], 3**8) == F(718, 729)
    assert [round(entropies[3, e], 4) for e in (1, 2)] == [8.9620, 8.6832]
    print("Positive menus: both witness paths and all nine uniform laws passed")


def negative_exp(x):
    """Rational alternating-series enclosure for exp(-x), 0 <= x <= 1."""
    assert isinstance(x, F) and 0 <= x <= 1
    term = total = F(1)
    for j in range(1, 26):
        term *= -x / j
        total += term
    return total, total - term


def rate_checks():
    # Scalar optimum at two rounds, enclosed without floating exponentials.
    for c, target in [(F(1, 10), F("0.48318317")), (F(1, 5), F("0.70676058"))]:
        lo, hi = target - F(5, 10**9), target + F(5, 10**9)
        assert lo - 1 + negative_exp(lo)[1] < c < hi - 1 + negative_exp(hi)[0]

    # Three-round optimum for c=1/10. At total x+y=s, relaxing the positive
    # parts gives d2 >= s-1-c+exp(-x-y*exp(x)). The maximizing exponent
    # x+y*exp(x) occurs at y=1-exp(-x). Check that both relaxations are tight.
    def difference(x):
        low, high = negative_exp(x)
        left = negative_exp((x + 1/low - 1)/2)[0] ** 2
        right = negative_exp((x + 1/high - 1)/2)[1] ** 2
        return x+1-high+left-F(6, 5), x+1-low+right-F(6, 5)

    lo = F("0.4861537429652577")
    hi = lo + F(1, 10**16)
    assert difference(lo)[1] < 0 < difference(hi)[0]
    assert lo-1+negative_exp(lo)[0] > F(1, 10)
    assert 1-negative_exp(lo)[1] > F(1, 10)
    assert F(".871166492883720") < lo+1-negative_exp(lo)[1]
    assert hi+1-negative_exp(hi)[0] < F(".871166492883721")

    def final_surplus(schedule, c):
        x = d = 0.0
        for y in schedule:
            x = max(y, x + max(y-c, 0))
            z = max(d-c, 0)
            a = 1-x+z+y
            d = z+y-a*(1-exp(-y/a))
        return d

    for schedule, c in [((.6, .4), .2), ((.45, .32, .23), .1)]:
        assert isclose(sum(schedule), 1) and final_surplus(schedule, c) < c
    # Perfect information versus static rates in (E).
    assert 1 - comb(3, 2)*F(1, 10) == F(7, 10)
    assert 1 - 2*F(1, 10) == F(4, 5)
    for r in range(2, 16):
        c = F(1, 2*comb(r, 2))
        assert sum((r-t)*c for t in range(1, r)) == F(1, 2)
        assert 1 - comb(r, 2)*c <= 1 - (r-1)*c

    # Growing-depth schedules. Parametrize kappa=2*w^2 for rational w.
    for w in (F(0), F(1, 4), F(1, 2), F(4, 5), F(1)):
        kappa = 2*w*w
        hard, soft = kappa/2, 1-(1-w)**2
        assert 0 <= hard <= soft <= 1
        assert 2*w-w*w == soft
        for rounds in (1, 2, 7, 17):
            triangular = [2*hard*j/(rounds*(rounds+1)) for j in range(rounds, 0, -1)]
            pools = [(1-w*t/rounds)**2 for t in range(rounds+1)]
            quadratic = [a-b for a, b in zip(pools, pools[1:])]
            assert sum(triangular) == hard and sum(quadratic) == soft
            for t, (y, z) in enumerate(zip(triangular, quadratic)):
                a = 1 - sum(triangular[:t])
                assert y*y*rounds*(rounds+1) <= 4*hard*a
                assert z*z*rounds**2 <= 4*w*w*pools[t]
        for beta in (F(0), F(1, 2), F(1)):
            for m in (hard, soft):
                private = beta + (1-beta)*m
                assert private == m + (1-m)*beta
                for v, h in product((F(1, 4), F(1)), (F(1, 3), F(1))):
                    assert v*(h-min(h, private)) == v*max(0, h-private)
    assert F(1, 2) + F(1, 2)*F(1, 2) == F(3, 4)
    assert isclose(.5+.5*(1-(1-sqrt(.5))**2), .25+1/sqrt(2))
    print("Rates: fixed optima, saturation, critical coefficients and schedule sums passed")


def check_losses():
    # Two blocks, two row draws in each. Compare the actual variance with
    # deletion errors, and check the mean estimate with the rational enclosure.
    laws = ((1, 2, 3), (3, 2, 1), (2, 2, 2))
    for locked in (set(), {(0, 2)}, {(0, 1), (1, 0)}):
        pool = 6-len(locked)
        for rows in product(laws, repeat=4):
            scale = 6**4
            first = second = influence = 0
            for vec in product(range(3), repeat=4):
                weight = prod(row[v] for row, v in zip(rows, vec))
                labels = [(j//2, v) for j, v in enumerate(vec)]
                loss = 4-len(set(labels)-locked)
                deleted = [3-len(set(labels[:i]+labels[i+1:])-locked) for i in range(4)]
                errors = sum((loss-b)**2 for b in deleted)
                assert errors <= 2*loss
                first += weight*loss
                second += weight*loss**2
                influence += weight*errors
            mu = F(first, scale)
            var = F(second, scale)-mu**2
            assert var <= F(influence, scale) <= 2*mu
            alpha = F(max(map(max, rows)), 6)
            assert mu >= 4-pool+pool*negative_exp(F(4, pool))[1]-4*alpha/(1-alpha)

    # Check the queue formula, including zero arrivals and carry-over.
    for e in range(3):
        for arrivals in product(range(4), repeat=6):
            q = 0
            for t, d in enumerate(arrivals, 1):
                q = max(0, q-e)+d
                assert q == e+max(sum(arrivals[a:t])-(t-a)*e for a in range(t))
    print("Loss and queue: heterogeneous products, deletion costs and suffix formula passed")


def check_seed_constructions():
    # Mixed-radix first writes use symbols from a fixed list. Decoding uses
    # their original indices with a shrinking list, keeping the first symbol.
    n = 7
    for r, e in ((1, 0), (2, 2), (3, 1), (4, 2), (6, 1)):
        m = min(n, 1+(r-1)*e)
        outputs = Counter()
        for tail in permutations(range(n), n-m):
            pool = sorted(set(range(n))-set(tail))
            for draft in product(*(pool[:j] for j in range(m, 0, -1))):
                remaining = pool[:]
                head = tuple(remaining.pop(pool.index(value)) for value in draft)
                assert head[0] == draft[0] and m-1 <= e*(r-1)
                outputs[head+tail] += 1
        assert len(outputs) == factorial(n) and set(outputs.values()) == {1}

    # A three-letter nonuniform relabeling list and one scheduled rewrite.
    # The candidate is known when its last row is chosen. Make rejected
    # words invalid by duplicating slot zero in the last slot.
    words = list(permutations(range(3)))
    relabelings = words + [words[0], words[0]]
    mass = Counter()
    for p in relabelings:
        for x, prob in [(words[0], F(2, 3)), (words[1], F(1, 3))]:
            mass[tuple(p[j] for j in x)] += prob/len(relabelings)
    t = F(2, 3)
    assert sum(mass.values()) == 1 and min(mass.values()) >= t/6
    raw = Counter()
    for x, prob in mass.items():
        keep = t/(6*prob)
        assert 0 <= keep <= 1
        raw[x] += prob*keep
        raw[x[:2]+(x[0],)] += prob*(1-keep)
    assert sum(raw.values()) == 1 and all(raw[x] == t/6 for x in words)
    print("Seeds: uniform digit decoding and exact thinning passed")


# Sufficient statistics for the five-slot diagnostic. No transcript, logits
# or model inputs are needed for the following arithmetic. Each tuple contains
# serial table v, serial table chi, then (valid singles, valid pair hits) for
# the serial, product and four-component arms. Both denominators are 10000.
DIAGNOSTIC = (
    # Permutations
    (0.11872025456171553, 0.001091178136424023, (1168, 10), (325, 2), (301, 0)),
    (0.07087380980340345, 0.00010714773070795201, (708, 1), (128, 0), (102, 0)),
    (0.13980668345343258, 0.00024467048950859344, (1411, 3), (267, 1), (229, 1)),
    (0.05781276539860079, 9.777943312047318e-05, (583, 0), (104, 0), (57, 0)),
    (0.15208854404697703, 0.0013098284754822014, (1485, 11), (404, 3), (513, 11)),
    (0.18535774283635348, 0.0020730343364723535, (1927, 19), (529, 6), (486, 16)),
    (0.15529760800257095, 0.000849831130133999, (1550, 9), (316, 1), (167, 0)),
    (0.46338176623041105, 0.0761774669497067, (4682, 766), (530, 1), (552, 2)),
    (0.132714618768301, 0.0007832383190866939, (1295, 10), (195, 0), (143, 0)),
    (0.9599975973288806, 0.3016243039690504, (9574, 2970), (664, 15), (1221, 87)),
    (0.5034697573825304, 0.0071457695891675495, (4973, 88), (647, 2), (885, 29)),
    (0.324845879029591, 0.0018227694679165344, (3209, 22), (414, 5), (265, 2)),
    (0.1581969675634603, 0.004796030198452058, (1593, 60), (320, 3), (329, 5)),
    (0.0969436938149345, 0.00015717062702244112, (987, 0), (108, 0), (59, 0)),
    (0.08424518614052436, 0.00026258627630538757, (854, 3), (215, 0), (141, 0)),
    (0.12969334972979416, 0.00028703029990099864, (1249, 2), (287, 0), (251, 1)),
    (0.06968683709783886, 7.821581920206462e-05, (678, 0), (65, 0), (49, 0)),
    (0.0962249816784988, 0.0001477137131934217, (936, 2), (231, 0), (168, 0)),
    (0.07162172316608206, 0.00011740836850505595, (730, 0), (82, 0), (35, 0)),
    (0.1920112744526137, 0.002032865616635402, (1875, 24), (1219, 53), (1170, 41)),
    (0.4748963527244482, 0.009946299331693352, (4744, 95), (662, 5), (961, 22)),
    (0.07295467487902062, 0.0001322916557509448, (704, 0), (59, 0), (29, 0)),
    (0.357073048114309, 0.0036662778554188997, (3613, 45), (361, 2), (288, 4)),
    (0.03849927704442871, 4.0734948907618666e-05, (370, 0), (75, 0), (65, 0)),
    # Sums
    (0.16198559885798047, 0.0019516911336097194, (1649, 20), (81, 0), (288, 0)),
    (0.4327790830213497, 0.015015472069695945, (4337, 156), (1407, 56), (1193, 30)),
    (0.06764763789411865, 0.0002934478749659142, (648, 3), (406, 3), (490, 6)),
    (0.21078769385432952, 0.00351456075835778, (2147, 35), (385, 2), (476, 3)),
    (0.9676507700810187, 0.7303917583460815, (9716, 7313), (7208, 5100), (6381, 3956)),
    (0.9706363838169245, 0.8706815653337378, (9718, 8747), (6676, 4318), (7443, 5408)),
    (0.5040521842323162, 0.031920130645681326, (5116, 314), (1699, 48), (1302, 27)),
    (0.4963898847832785, 0.06349836845473562, (4947, 639), (1209, 52), (1193, 32)),
    (0.19151320452118595, 0.0018385000643579117, (1940, 23), (455, 2), (537, 6)),
    (0.5272414110078782, 0.09028602346453359, (5270, 944), (1675, 67), (1327, 38)),
    (0.7176744838804607, 0.20828145253024857, (7098, 2116), (1703, 114), (1226, 47)),
    (0.2875435832137173, 0.009004926960632915, (2885, 75), (641, 7), (751, 10)),
    (0.47347657634912077, 0.04121897128253976, (4674, 396), (1661, 89), (1367, 60)),
    (0.20097076871243325, 0.0047767776738378, (2060, 49), (968, 51), (1537, 162)),
    (0.22879909248404737, 0.01013280047397556, (2269, 101), (596, 10), (825, 15)),
    (0.22365993695964967, 0.004684711815644684, (2230, 58), (820, 15), (641, 9)),
    (0.4381134943913179, 0.060747008411393064, (4444, 616), (1744, 65), (1349, 51)),
    (0.3561464852799148, 0.022198321290857047, (3599, 228), (518, 9), (604, 5)),
    (0.06895651932692462, 0.0001597395455190432, (680, 0), (176, 4), (291, 0)),
    (0.12431510160690684, 0.0005463392796697859, (1268, 4), (143, 0), (343, 2)),
    (0.49808981881750247, 0.08856335688556441, (5007, 874), (895, 23), (856, 19)),
    (0.44405616699794176, 0.06382475023975484, (4486, 632), (2692, 186), (2019, 107)),
    (0.13321428945744862, 0.002313022604413352, (1347, 26), (1369, 68), (1013, 13)),
    (0.12813465151953007, 0.003089128754214049, (1303, 32), (574, 15), (814, 21)),
)


def lower_limit(successes):
    """Numerical one-sided binomial inversion using the upper tail.

    Below the empirical frequency the terms from the observed count to the
    right decrease. Sum relative to that first mass, avoiding large binomials.
    """
    n = 10000
    k = successes
    assert 0 <= k <= n
    if k == 0:
        return 0.0
    log_comb = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)
    lo, hi = 0.0, k/n
    for _ in range(46):
        p = (lo+hi)/2
        term = rel = 1.0
        for i in range(k, n):
            term *= ((n-i)/(i+1)) * (p/(1-p))
            rel += term
            if term < 1e-19:
                break
        log_tail = log_comb + k*log(p) + (n-k)*log1p(-p) + log(rel)
        if log_tail < -log(5760):
            lo = p
        else:
            hi = p
    return lo


def score(v, collision):
    return max(max(0, 2*v-1)**2, v**6) / collision


def check_diagnostic():
    """Numerical reproduction to the printed precision from summaries."""
    assert len(DIAGNOSTIC) == 48
    assert 48*809 == 38832 and 48*4*5**5 == 600000
    assert 48*3*30000 == 4320000
    assert F(factorial(5)**2, 5**5) == F("4.608")
    cardinalities = (factorial(5), sum(sum(x) == 10 for x in product(range(5), repeat=5)))
    assert cardinalities == (120, 381)
    for family, size in enumerate(cardinalities):
        assert score(1, 1/size) == size
        cut = (4/size)**.25
        assert round(cut, 4) == (0.4273, 0.3201)[family]
        above = insufficient = 0
        exact, sampled, refined, refined_sample = [], [], [], []
        for v, chi, *cells in DIAGNOSTIC[24*family:24*(family+1)]:
            assert 0 < v < 1 and v*v/size <= chi <= v*v
            assert len(cells) == 3
            limits = []
            for singles, pairs in cells:
                low = max(0, lower_limit(singles)-1e-10)
                upper = min(1, 1-lower_limit(10000-pairs)+2e-10)
                limits.append((low, upper))
            assert score(*limits[1]) <= 1 and score(*limits[2]) <= 4
            a, b = limits[0]
            exact.append(score(v, chi))
            sampled.append(score(a, b))
            if v <= cut:
                insufficient += 1
            elif exact[-1] <= 4:
                above += 1
            if family == 0:
                refined.append(max(exact[-1], v**3/(4.608*chi)))
                refined_sample.append(max(sampled[-1], a**3/(4.608*b)))
        assert (insufficient, above) == ((20, 4), (12, 12))[family]
        assert max(exact) < 4 and max(sampled) < 4
        assert round(max(exact), 4) == (2.8061, 1.1977)[family]
        assert round(max(sampled), 4) == (2.5798, 1.1587)[family]
        drop = fsum(x-y for x, y in zip(exact, sampled))/24
        assert round(drop, 4) == (0.1244, 0.0476)[family]
        if family == 0:
            assert sum(x > 4 for x in refined) == 1
            assert round(max(refined), 4) == 4.0812 and max(refined_sample) < 4
    print("Five slots: 0/24 and 0/24 primary detections, one refined table detection")


def main():
    if not __debug__:
        raise SystemExit("Run without optimization to enable assertions.")
    check_four()
    check_ten()
    check_menus()
    rate_checks()
    check_losses()
    check_seed_constructions()
    check_diagnostic()
    print("All finite checks passed.")


if __name__ == "__main__":
    main()
