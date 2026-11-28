# A solve that fails says why in model terms. These run on the failure exits only. eqname(i) and name(j) give the
# JuMP name of equation i and of unknown j (column j of J[:, U]).

some(v, f, most=5) = join((f(i) for i in first(v, most)), ", ") * (length(v) > most ? " and $(length(v) - most) more" : "")

# The largest residuals, and the bound that held the last steps. caps: per iteration, the unknown whose lower bound
# capped the step (0: none).
function largest(r, caps, eqname, name)
    s = "; largest residuals: " * join((@sprintf("%s = %.1e", eqname(i), r[i]) for i in partialsortperm(abs.(r), 1:min(5, length(r)); rev=true)), ", ")
    (isempty(caps) || caps[end] == 0) && return s
    k = length(caps) - something(findlast(!=(caps[end]), caps), 0)
    s * "; step held by the lower bound of $(name(caps[end])) for $k consecutive iteration" * (k > 1 ? "s" : "")
end

# What makes the Jacobian J, just factored into K, singular or nearly so ("" if it is neither).
function dependent(K, J, eqname, name)
    N = size(J, 1)
    nf = sort!(unique(rowvals(J)[findall(!isfinite, nonzeros(J))]))
    isempty(nf) || return ": derivatives not finite in " * some(nf, eqname)
    Lf, Uf, p, q = K.L, K.U, K.p, K.q     # Lf Uf = (R J)[p, q], R a row scaling: it holds also when UMFPACK reports failure
    d = abs.(diag(Uf))
    k = argmin(d)
    (all(isfinite, d) && d[k] <= 1e-10 * maximum(d)) || return ""
    s = issuccess(K) ? @sprintf("; nearly singular Jacobian (pivot ratio %.0e): ", d[k] / maximum(d)) : ": "
    rowof, colof = matching(J)
    all(>(0), rowof) || (s *= "structural rank $(count(>(0), rowof)) of $N, unmatched equations " * some(findall(iszero, colof), eqname) *
                              "; unmatched variables " * some(findall(iszero, rowof), name) * "; ")
    # A matching names nothing when the rank is lost in the numbers (an equation written twice), and which
    # equation it leaves out is arbitrary. The null vectors of Uf, its smallest pivot taken as zero, give the
    # dependent equations and the variables they leave free. The zero pivots alone would not: with more
    # than one, their rows and columns can lie outside the dependent set.
    l = findlast(==(d[k]), d)
    z = [UpperTriangular(Uf[1:k-1, 1:k-1]) \ -Vector(Uf[1:k-1, k]); 1.0]                 # J[:, q[1:k]] z = 0
    t = UnitLowerTriangular(Lf)' \ [zeros(l - 1); 1.0; UpperTriangular(Uf[l+1:N, l+1:N])' \ -Vector(Uf[l, l+1:N])]   # t' (R J)[p, :] = 0
    heavy(v) = sort!(findall(>(1e-8 * maximum(abs, v)), abs.(v)); by=i -> -abs(v[i]))   # what weighs in the null vector v, heaviest first
    s * "linearly dependent equations " * some(heavy(t), i -> eqname(p[i])) * "; undetermined variables " * some(heavy(z), i -> name(q[i]))
end

# Maximum matching of equations (rows) to unknowns (columns) on the nonzero pattern of J, by augmenting
# paths found breadth-first (no recursion: 20,000 rows). A 0 marks a row or a column left unmatched.
function matching(J)
    N, rows = size(J, 1), rowvals(J)
    rowof, colof, seen, from = zeros(Int, N), zeros(Int, N), zeros(Int, N), zeros(Int, N)
    for c in 1:N
        queue, h, free = [c], 0, 0
        while free == 0 && (h += 1) <= length(queue)
            for i in view(rows, nzrange(J, queue[h]))
                seen[i] == c && continue
                seen[i], from[i] = c, queue[h]
                colof[i] == 0 && (free = i; break)
                push!(queue, colof[i])
            end
        end
        while free > 0                    # the path back to c: each of its columns takes the row that reached it
            j = from[free]
            rowof[j], colof[free], free = free, j, rowof[j]
        end
    end
    rowof, colof
end
