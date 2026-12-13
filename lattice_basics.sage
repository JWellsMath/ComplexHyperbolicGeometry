# Functions to turn complex nxn matrices into real 2n x 2n matrices.
# Convention: a complex row vector (x_1 + i y_1, ..., x_n + i y_n) is the real
# row vector (x_1, y_1, ..., x_n, y_n), and z acts by right multiplication:
#     (x, y) * cpx_to_re(z) = (Re(w z), Im(w z))   where w = x + i y.
# So for complex matrices, cpx_to_re_mat(M) * cpx_to_re_mat(N) = cpx_to_re_mat(M*N).

def cpx_to_re( cpx_z ):
    return Matrix([
        [  cpx_z.real(), cpx_z.imag() ],
        [ -cpx_z.imag(), cpx_z.real() ]
        ])

def cpx_to_re_mat( cpx_mat ):
    return block_matrix([[ cpx_to_re(cpx_mat[i,j]) for j in range(cpx_mat.ncols())]
                         for i in range(cpx_mat.nrows()) ], subdivide=False)

from sage.misc.prandom import choice, randint   # Sage's RNG: respects set_random_seed()

def random_GLnZ( n=8, num_ops=100 ):
    # Random element of GL(n, ZZ), built as a product of num_ops random
    # elementary row operations applied to the identity.  Each operation is
    # invertible over ZZ, so the result always has determinant +-1.
    # (randint(a, b) includes both endpoints.)
    if n < 2:
        raise ValueError("n must be at least 2")
    mat = identity_matrix(ZZ, n)
    for j in range(num_ops):
        oper = choice(["row_swap","row_scale","add_one_row_to_another"])
        if oper == "row_swap":
            r1 = randint(0, n-1)
            r2 = randint(0, n-1)
            while r2 == r1:
                r2 = randint(0, n-1)
            mat.swap_rows(r1, r2)                      # swap row r1 and row r2
        elif oper == "row_scale":
            r1 = randint(0, n-1)
            expo = randint(0, 1)
            mat.rescale_row(r1, (-1)^expo)             # row r1 -> (-1)^expo * row r1
        elif oper == "add_one_row_to_another":
            r1 = randint(0, n-1)
            r2 = randint(0, n-1)
            while r2 == r1:
                r2 = randint(0, n-1)
            expo = randint(0, 1)
            mat.add_multiple_of_row(r2, r1, (-1)^expo) # row r2 -> row r2 + (-1)^expo * row r1
    return mat


# Basis matrix for my favorite Z-lattice.
# The complex matrix lives in SR (i = sqrt(-1)); change_ring(ZZ) makes B an
# honest integer matrix so the lattice and kernel computations below are exact.
B = cpx_to_re_mat(Matrix([[1,1,1,1],[0,1+i,0,1+i],[0,0,1+i,1+i],[0,0,0,(1+i)^2]])).change_ring(ZZ)
G = B * B.T
U = random_GLnZ(8,10)
P = U * G * U.T

# Makes a ZZ-lattice whose basis is given by the rows of B.
# span_of_basis keeps the rows of B as the basis (span() would echelonize,
# IntegerLattice() would LLL-reduce), so L.coordinates(v) gives coordinates
# with respect to the rows of B.
L = (ZZ^B.ncols()).span_of_basis(B.rows())

def preserves_lattice( mat, basis=B ):
    # True if v * mat lies in L for every v in L, i.e. basis * mat * basis^-1
    # (the matrix of mat in lattice coordinates) is integral.
    return (basis * mat * basis.inverse()).denominator() == 1

def eigenlattice( mat, ev, basis=B ):
    # mat in End(L), acts by multiplication on the right (v * M = w).
    # ev is a real eigenvalue of mat: rational, or an element of a real number
    # field such as QQbar(sqrt(2)) converted with ev.as_number_field_element(),
    # or simply sqrt(2) given as an element of QuadraticField(2).
    #
    # A lattice vector is v = c * basis with c in ZZ^n, and it lies in the
    # ev-eigenspace iff  c * A = 0  where  A = basis * (mat - ev*Id).
    # The integer solutions c form a saturated ZZ-module; multiplying a basis
    # of it by `basis` gives a basis of L ∩ (ev-eigenspace).
    #
    # Returns a matrix whose rows are a basis for that ZZ-lattice.
    n = mat.nrows()
    A = basis * (mat - ev * identity_matrix(n))
    K = A.base_ring()

    if K is ZZ or K is QQ:
        A_rat = A.change_ring(QQ)
    elif K is SR:
        raise TypeError("give mat and ev exactly (ZZ, QQ or a number field), not symbolically")
    else:
        # Number field entries: write each entry in the power basis of K.
        # c * A = 0 (c rational) iff c * A_j = 0 for every coordinate j, so
        # stack the coordinate matrices side by side.
        d = K.degree()
        A_rat = block_matrix([[ A.apply_map(lambda a, j=j: a.vector()[j], QQ)
                                for j in range(d) ]], subdivide=False)

    A_int = (A_rat * A_rat.denominator()).change_ring(ZZ)   # same kernel
    C = A_int.left_kernel().basis_matrix()                  # saturated in ZZ^n
    return C * basis

def eigenlattices( mat, basis=B ):
    # All rational eigenvalues of mat, each with its eigenlattice.
    return { ev: eigenlattice(mat, ev, basis)
             for ev in mat.charpoly().roots(QQ, multiplicities=False) }

def joint_eigenlattice( mats, evs, basis=B ):
    # mats = [M_1, ..., M_k] in End(L), acting on the right (v * M = w);
    # evs  = [e_1, ..., e_k] rational eigenvalues.
    # Returns a matrix whose rows are a ZZ-basis of
    #     L ∩ {v : v * M_t = e_t v for every t}.
    # Same idea as eigenlattice(): v = c * basis lies in the joint eigenspace
    # iff c * A_t = 0 for all t, where A_t = basis * (M_t - e_t*Id).  Putting
    # the A_t side by side turns this into one integer left kernel, which is
    # automatically saturated (no separate intersections needed).
    n = basis.ncols()
    A = block_matrix([[ (basis * (M - e * identity_matrix(n))).change_ring(QQ)
                        for M, e in zip(mats, evs) ]], subdivide=False)
    A_int = (A * A.denominator()).change_ring(ZZ)
    C = A_int.left_kernel().basis_matrix()
    return C * basis

def joint_eigenlattice_matrix( mats, evs=(1, -1), basis=B ):
    # Stacks ZZ-bases of all joint eigenlattices of the commuting matrices
    # mats, one block per pattern (e_1, ..., e_k) with each e_t in evs
    # (default: all sign patterns, as for Pauli-type involutions).
    # Patterns whose joint eigenlattice is 0 are skipped.
    # Returns (M, labels): the rows of M are the basis vectors, and labels[r]
    # is the eigenvalue pattern of row r.
    from itertools import product
    rows, labels = [], []
    for pattern in product(evs, repeat=len(mats)):
        J = joint_eigenlattice(mats, pattern, basis)
        rows += J.rows()
        labels += [pattern] * J.nrows()
    return matrix(ZZ, len(rows), basis.ncols(), rows), labels

def pauli_Z(b, ring=ZZ):
    # b: bitstring like "101" (or a list/tuple of 0/1). n = len(b).
    # Returns the 2^n x 2^n diagonal matrix M_b with v * M_b = Z_b(v), where
    #   (Z_b(v))_j = (-1)^(b.j) v_j,   j = 0, ..., 2^n - 1,
    # and b.j = sum_k b_k j_k mod 2, with j written as an n-bit string
    # (leftmost bit of b pairs with the most significant bit of j).
    bits = [int(c) for c in b]
    if any(x not in (0, 1) for x in bits):
        raise ValueError("b must be a string of 0s and 1s")
    n = len(bits)
    bmask = int("".join(map(str, bits)), 2) if n else 0
    return diagonal_matrix(ring, [(-1)^(bin(bmask & j).count("1")) for j in range(2^n)])

def pauli_X(b, ring=ZZ):
    # b: bitstring like "101" (or a list/tuple of 0/1). n = len(b).
    # Returns the 2^n x 2^n permutation matrix M_b with v * M_b = X_b(v), where
    #   (X_b(v))_j = v_{b \oplus j},   j = 0, ..., 2^n - 1,
    # and b \oplus j is bitwise XOR, with j written as an n-bit string
    # (same bit order as pauli_Z: leftmost bit of b is the most significant).
    # Since (v * M)_j = sum_k v_k M[k,j], this means M[k,j] = 1 iff k = b XOR j.
    # M_b is symmetric and M_b^2 = Id (XOR with b is an involution).
    bits = [int(c) for c in b]
    if any(x not in (0, 1) for x in bits):
        raise ValueError("b must be a string of 0s and 1s")
    n = len(bits)
    bmask = int("".join(map(str, bits)), 2) if n else 0
    N = 2^n
    M = matrix(ring, N, N, sparse=False)
    for j in range(N):
        M[bmask ^^ j, j] = 1
    return M

# ---------------------------------------------------------------------------
# Quick checks (run with: load("lattice_basics.sage"))
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # Lattice 1
    print("B =")
    print(B)

    # Work in lattice COORDINATES: a vector of L is c * B with c in ZZ^8, and
    # the Gram matrix of L in this basis is G = B * B^T.  The Pauli-Z's act on
    # the ambient R^8 (v -> v * Z); in coordinates that map is
    #     c -> c * (B * Z * B^-1),
    # so S = B Z B^-1 acts on c, and the lattice it must preserve is ZZ^8.
    # Hence basis=Id below (the default basis=B would treat S as acting on
    # ambient vectors v, which is a different map).
    Id = identity_matrix(ZZ, 8)
    S100 = B * pauli_Z("100") * B.inverse()
    S010 = B * pauli_Z("010") * B.inverse()
    S001 = B * pauli_Z("001") * B.inverse()
    print("S100, S010, S001 preserve ZZ^8 (lattice coords w.r.t. B):",
          [preserves_lattice(S, Id) for S in (S100, S010, S001)])

    # Simultaneous eigenlattices for each sign pattern; rows are coordinate
    # vectors, so the Gram matrix of these basis vectors is J * G * J^T.
    J1, labelsJ1 = joint_eigenlattice_matrix([S100], basis=Id)
    J2, labelsJ2 = joint_eigenlattice_matrix([S100, S010], basis=Id)
    J3, labelsJ3 = joint_eigenlattice_matrix([S100, S010, S001], basis=Id)

    print("Observe that this is block-diagonal")
    print( J3 * G * J3.T)

    print("")

    # Lattice 2: the same lattice L with basis U * B (U in GL(8,ZZ)), so its
    # Gram matrix is P = U * G * U^T.  Coordinates change by c' = c * U^-1, and
    # the same ambient maps become (U B) Z (U B)^-1 = U * S * U^-1 -- so this
    # conjugation is the right way round.
    print("UB = ")
    print(U*B)

    T1 = U * S001 * U.inverse()
    T2 = U * S100 * U.inverse()
    T3 = U * S010 * U.inverse()
    print("T1, T2, T3 preserve ZZ^8 (lattice coords w.r.t. U*B):",
          [preserves_lattice(T, Id) for T in (T1, T2, T3)])

    # Simultaneous eigenlattices in the new coordinates.
    K1, labelsK1 = joint_eigenlattice_matrix([T1], basis=Id)
    K2, labelsK2 = joint_eigenlattice_matrix([T1,T2], basis=Id)
    K3, labelsK3 = joint_eigenlattice_matrix([T1,T2,T3], basis=Id)

    print("Observe that this is block-diagonal")
    print( K3 * P * K3.T )
