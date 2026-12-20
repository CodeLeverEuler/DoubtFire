# DoubtFire: An Error Analysis Engine

DoubtFire is a numerical error analysis package which tests whether linear error propagation is sufficient for accurate measurements. It automatically checks bias percentage and accordingly chooses whether the given model requires first-order analysis, second-order analysis, or Monte Carlo simulation of uncertainty. The uncertainty engine is written in zero-dependency C++ and bound to Python for user ergonomics.

## Header Files

- `mathgrad.hpp`
  - Forward Mode Automatic Differentiation
  - Reverse Mode Automatic Differentiation
- `errorpropagators.hpp`
  - For Numerical Samples:
    - Expectation Calculation
    - Standard Deviation Calculation
    - Correlation Matrix Helper Function
  - Error Propagators:
    - First Order
    - Second Order
    - Monte Carlo Simulator

> **Note:** These header files can be used independently of DoubtFire for mathematical applications.
