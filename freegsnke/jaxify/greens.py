import jax
import jax.numpy as jnp

# Physical constants
mu0 = 4e-7 * jnp.pi

@jax.jit
def Greens(Rc, Zc, R, Z):
    """
    Calculate poloidal flux at (R,Z) due to a unit current
    at (Rc,Zc) using Greens function

    """

    # Detect the precision of the input
    dtype = R.dtype
    eps = jnp.finfo(dtype).eps * 10.0  # Use a small multiple of the machine limit

    # Calculate k^2
    k2 = 4.0 * R * Rc / ((R + Rc) ** 2 + (Z - Zc) ** 2)

    # Clip to between 0 and 1 to avoid nans e.g. when coil is on grid point
    k2 = jnp.clip(k2, eps, 1.0 - eps)
    k = jnp.sqrt(k2)

    # Note definition of ellipk, ellipe in scipy is K(k^2), E(k^2)
    return (
        (mu0 / (2.0 * jnp.pi))
        * jnp.sqrt(R * Rc)
        * ((2.0 - k2) * ellipk(k2) - 2.0 * ellipe(k2))
        / k
    )

# Elliptical functions
# Polynomial expressions taken from
# Methods and Programs for Mathematical Functions
# by Stephen L. Moshier, E. Horwood, 1989
# https://www.moshier.net/methprog.pdf
# pages 387 and 392

@jax.custom_jvp
def ellipk(m):
    A=jnp.array([1.37982864606273237150E-4,
                2.28025724005875567385E-3,
                7.97404013220415179367E-3,
                9.85821379021226008714E-3,
                6.87489687449949877925E-3,
                6.18901033637687613229E-3,
                8.79078273952743772254E-3,
                1.49380448916805252718E-2,
                3.08851465246711995998E-2,
                9.65735902811690126535E-2,
                1.38629436111989062502E0
                ])
    B=jnp.array([2.94078955048598507511E-5,
                9.14184723865917226571E-4,
                5.94058303753167793257E-3,
                1.54850516649762399335E-2,
                2.39089602715924892727E-2,
                3.01204715227604046988E-2,
                3.73774314173823228969E-2,
                4.88280347570998239232E-2,
                7.03124996963957469739E-2,
                1.24999999999870820058E-1,
                4.99999999999999999821E-1
                ])
    return jnp.polyval(A,1-m) - jnp.log(1-m)*jnp.polyval(B,1-m)

@ellipk.defjvp
def _ellipk_jvp(primals, tangents):
    m, = primals
    m_dot, = tangents
    dKdk = m_dot*((ellipe(m)/((2*m)*(1-m))) - (ellipk(m)/(2*m)))
    return ellipk(m), dKdk

@jax.custom_jvp
def ellipe(m):
    A=jnp.array([1.53552577301013293365E-4,
                2.50888492163602060990E-3,
                8.68786816565889628429E-3,
                1.07350949056076193403E-2,
                7.77395492516787092951E-3,
                7.58395289413514708519E-3,
                1.15688436810574127319E-2,
                2.18317996015557253103E-2,
                5.68051945617860553470E-2,
                4.43147180560990850618E-1,
                1.00000000000000000299E0
                ])
    B=jnp.array([3.27954898576485872656E-5,
                1.00962792679356715133E-3,
                6.50609489976927491433E-3,
                1.68862163993311317300E-2,
                2.61769742454493659583E-2,
                3.34833904888224918614E-2,
                4.27180926518931511717E-2,
                5.85936634471101055642E-2,
                9.37499997197644278445E-2,
                2.49999999999888314361E-1
                ])

    return jnp.polyval(A,1-m) - jnp.log(1-m)*((1-m)*jnp.polyval(B,1-m))

@ellipe.defjvp
def _ellipe_jvp(primals, tangents):
    m, = primals
    m_dot, = tangents
    dEdk = m_dot*(ellipe(m)-ellipk(m))/(2.0*m)
    return ellipe(m), dEdk