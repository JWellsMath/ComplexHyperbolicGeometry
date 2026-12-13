# Functions to turn complex nxn matrices into real 2n x 2n matrices

def cpx_to_re( cpx_z ):
    return Matrix([
    	   [ cpx_z.real(), cpx_z.imag() ],
	   [ -cpx_z.imag(), cpx_z.real() ]
	   ])

def cpx_to_re_mat( cpx_mat ):
    return block_matrix([[ cpx_to_re(cpx_mat[i,j]) for j in range(cpx_mat.ncols())] for i in range(cpx_mat.nrows()) ])

# Basis matrix for my favorite Z-lattice
B = cpx_to_re_mat(Matrix([[1,1,1,1],[0,i,i,i],[0,0,1,i],[0,0,0,1+i]]))

# Makes a ZZ-lattice whose basis is given by the rows of B.
L = ... ?

def eigenlattice( mat, eval ):
    # mat in End(L), acts by multiplication on the right (v * M = w)
    # Compute a matrix whose rows are a basis for the real "eval"-eigenspace of mat
    # Returns a matrix whose rows are a basis for the ZZ-lattice (intersection of L and the "eval"-eigenspace)