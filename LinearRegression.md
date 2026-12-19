# Linear Regression, Least Squares and Gradient Descent
 
A beginner-friendly, step-by-step course on how a machine learning model learns a straight-line relationship from data. It starts from pure intuition (predicting house prices), builds up the mathematics one idea at a time, and ends with a working implementation in plain Python, NumPy and Matplotlib.
 
If you are reading this months from now and have forgotten everything, start at [Section 2](#2-introduction-to-linear-regression) and read in order. Every section assumes only the sections before it.
 
## Contents
 
- [1. How to Use This README](#1-how-to-use-this-readme)
- **[Part 1: Understanding Linear Regression](#part-1-understanding-linear-regression)**
  - [2. Introduction to Linear Regression](#2-introduction-to-linear-regression)
  - [3. Understanding the Linear Regression Model](#3-understanding-the-linear-regression-model)
  - [4. Actual Values vs. Predicted Values](#4-actual-values-vs-predicted-values)
  - [5. Why Do We Need Least Squares?](#5-why-do-we-need-least-squares)
  - [6. Understanding the Cost Function Graphically](#6-understanding-the-cost-function-graphically)
- **[Part 2: Understanding Gradient Descent](#part-2-understanding-gradient-descent)**
  - [7. Introduction to Gradient Descent](#7-introduction-to-gradient-descent)
  - [8. The Gradient Descent Update Rule](#8-the-gradient-descent-update-rule)
  - [9. Numerical Gradient Descent Example](#9-numerical-gradient-descent-example)
  - [10. Understanding the Learning Rate](#10-understanding-the-learning-rate)
  - [11. Derivative vs. Gradient](#11-derivative-vs-gradient)
- **[Part 3: From Simple to Multiple Linear Regression](#part-3-from-simple-to-multiple-linear-regression)**
  - [12. Understanding Multiple Linear Regression](#12-understanding-multiple-linear-regression)
  - [13. Understanding the Regression Plane](#13-understanding-the-regression-plane)
- **[Part 4: Gradient Descent with Multiple Features](#part-4-gradient-descent-with-multiple-features)**
  - [14. How Does Gradient Descent Work with Multiple Weights?](#14-how-does-gradient-descent-work-with-multiple-weights)
- **[Part 5: Matrix Representation](#part-5-matrix-representation)**
  - [15. Understanding the Matrix Representation of Linear Regression](#15-understanding-the-matrix-representation-of-linear-regression)
- **[Part 6: Practical Python Implementation](#part-6-practical-python-implementation)**
  - [16. Implementing Linear Regression from Scratch](#16-implementing-linear-regression-from-scratch)
- **[Part 7: Practical Exercises](#part-7-practical-exercises)**
  - [17. Test Your Understanding](#17-test-your-understanding)
- **[Part 8: Solutions](#part-8-solutions)**
  - [18. Exercise Solutions](#18-exercise-solutions)
- **[Part 9: Common Mistakes and Important Distinctions](#part-9-common-mistakes-and-important-distinctions)**
  - [19. Common Misunderstandings](#19-common-misunderstandings)
- **[Part 10: Final Revision Sheet](#part-10-final-revision-sheet)**
  - [20. Quick Revision](#20-quick-revision)
 
---
 
### 1. How to Use This README
 
**Reading path.** Read Parts 1 to 6 in order. Try the exercises in Part 7 on paper before you look at Part 8. Use Part 10 as a quick refresher once you have worked through everything at least once.
 
**Repository layout.**
 
```text
.
├── README.md                          <- this file
├── requirements.txt                   <- numpy and matplotlib
├── images/                            <- every figure used in this README
└── scripts/
    ├── generate_figures.py            <- recreates the concept figures (sections 3-13)
    ├── simple_linear_regression.py    <- Implementation A (section 16)
    ├── multiple_linear_regression.py  <- Implementation B (section 16)
    └── verify_numbers.py              <- re-checks every worked example and exercise answer
```
 
**Running the code.** Install the two dependencies and run any script from the repository root:
 
```bash
pip install -r requirements.txt
python scripts/generate_figures.py
python scripts/simple_linear_regression.py
python scripts/multiple_linear_regression.py
python scripts/verify_numbers.py
```
 
**Notation used everywhere in this document.** The same symbols are used in every section, so you only need to learn them once.
 
| Symbol | Meaning | Example |
|---|---|---|
| $m$ | Number of training examples (houses) | 5 houses |
| $n$ | Number of input features | 3 (area, bedrooms, bathrooms) |
| $i$ | Index of a house, from 1 to $m$ | $i = 2$ is the second house |
| $j$ | Index of a feature, from 1 to $n$ | $j = 1$ is the area |
| $x$ | A single input feature (simple regression) | area in m² |
| $x_{ij}$ | Value of feature $j$ for house $i$ | $x_{21}$ = area of house 2 |
| $y_i$ | Actual target value (true price) of house $i$ | 250,000 MAD |
| $\hat{y}_i$ | Predicted value for house $i$ ("y-hat") | 240,000 MAD |
| $e_i$ | Residual of house $i$, defined as $y_i - \hat{y}_i$ | +10,000 MAD |
| $w$, $w_j$ | Weight (one per feature) | 2,000 MAD per m² |
| $b$ | Bias | 50,000 MAD |
| $L$ | Loss (cost) function. From Section 6 onward we use the MSE | |
| $\alpha$ | Learning rate | 0.1 |
 
**A note on units.** Prices are in Moroccan dirhams (MAD) and areas in square metres. For some hand calculations with gradient descent (Sections 11, 14 and 16) the numbers are rescaled to something like "area in tens of m²" and "price in 100,000 MAD" so that the arithmetic stays readable. Whenever that happens, the text says so explicitly.
 
**A note on the numbers.** All worked examples in this README were recomputed with code (`scripts/verify_numbers.py`). The datasets are small and invented for teaching, so the results show how the ideas work, not what real house prices look like.
 
---
 
## Part 1: Understanding Linear Regression
 
### 2. Introduction to Linear Regression
 
#### What is machine learning, here?
 
In traditional programming you write the rules yourself: "if the area is above 100 m², add this much to the price". In machine learning you do the opposite. You show the computer many examples (houses whose real prices are known) and let it **discover the rules from the data**.
 
Linear Regression is the simplest and most important example of this idea. It learns a rule of the form
 
> "take the inputs, multiply each by a number, add everything up, and that is the prediction."
 
The numbers it multiplies by are not typed in by a human. They are *learned* from the examples.
 
#### What problem does it solve?
 
Linear Regression solves **regression problems**: predicting a *number* (a price, a temperature, a salary) from one or more other numbers. It assumes that the output changes in a roughly straight-line way when an input changes.
 
#### A running example: predicting house prices
 
Imagine you collected data about houses that were recently sold:
 
| House | Area (m²) | Price (MAD) |
|---|---|---|
| 1 | 50 | 160,000 |
| 2 | 80 | 200,000 |
| 3 | 100 | 250,000 |
| 4 | 120 | 310,000 |
| 5 | 150 | 330,000 |
 
Bigger houses cost more, but not in a perfectly predictable way. A new house of 110 m² is about to be listed. Can we estimate its price from this history? That is exactly what Linear Regression does: it uses the **relationship between area and price in past data** to make a **prediction for a house it has never seen**.
 
#### The vocabulary
 
| Term | Meaning | In our example |
|---|---|---|
| **Input (feature)** | A measurable property used to make a prediction | The area of the house |
| **Output (target)** | The value we want to predict | The price of the house |
| **Model** | A mathematical rule that turns inputs into a prediction. It has adjustable numbers called parameters | A straight line with a slope and a starting height |
| **Prediction** | The output the model produces for a given input | "A 110 m² house will cost about X MAD" |
| **Training data** | Examples where both the input and the true output are known | The five houses in the table above |
 
#### What does "training a model" mean?
 
A model starts with arbitrary parameter values, so its first predictions are bad. **Training means adjusting the parameters, step by step, until the predictions on the training data are as close as possible to the true values.** Everything in this README is about answering three questions:
 
1. How do we measure "close"? (Sections 4 to 6)
2. How do we adjust the parameters to get closer? (Sections 7 to 11)
3. What changes when there is more than one input? (Sections 12 to 16)
 
```mermaid
flowchart LR
    A["Training data: areas and known prices"] --> B["Training: adjust parameters until predictions are close to the real prices"]
    B --> C["Trained model"]
    D["New house: only the area is known"] --> C
    C --> E["Predicted price for the new house"]
```
 
> **Takeaway.** A regression model learns a relationship between inputs (features) and a numeric output (target) from training data, and then uses that relationship to predict the output for new inputs. Training means tuning the model's parameters so predictions match the known answers as well as possible.
 
---
 
### 3. Understanding the Linear Regression Model
 
#### The equation
 
With one input feature, the Linear Regression model is the equation of a straight line:
 
$$\hat{y} = wx + b$$
 
| Part | Name | Meaning |
|---|---|---|
| $x$ | Input feature | The thing we know (house area in m²) |
| $w$ | Weight | How much the prediction changes when $x$ increases by 1. It is the **slope** of the line |
| $b$ | Bias | The prediction when $x = 0$. It is where the line crosses the vertical axis, so it **shifts the line up or down** |
| $\hat{y}$ | Predicted value ("y-hat") | The model's guess for the target |
 
The hat on $\hat{y}$ is a reminder that this is a *guess*. The true value is written $y$ (without a hat).
 
#### What do the weight and the bias mean intuitively?
 
- The **weight** is the *price of one extra unit of the feature*. If $w = 2{,}000$, then each extra square metre adds 2,000 MAD to the prediction.
- The **bias** is the *baseline*: the prediction before any feature has contributed. If $b = 50{,}000$, the model starts from 50,000 MAD and then adds the area-dependent part. (A house with 0 m² does not exist, so do not read the bias as a real price. It is simply where the line starts.)
 
#### A numerical example
 
Suppose a model uses:
 
- weight $w = 2{,}000$ MAD per m²
- bias $b = 50{,}000$ MAD
- a house with area $x = 100$ m²
 
Step by step:
 
1. Write the equation: $\hat{y} = wx + b$
2. Substitute the values: $\hat{y} = 2{,}000 \times 100 + 50{,}000$
3. Multiply: $\hat{y} = 200{,}000 + 50{,}000$
4. Add: $\hat{y} = 250{,}000$ MAD
 
The model predicts **250,000 MAD**.
 
This is a **prediction**, not a fact. The model's opinion is "a 100 m² house should cost about 250,000 MAD", based on the parameters it has. The real house may sell for 240,000 or 265,000. The difference between the two is exactly what we will study in Section 4.
 
![The regression line y-hat = 2000x + 50000 with five data points and the prediction for 100 square metres marked](images/01_regression_line.png)
 
*Figure 1. The model is a straight line. The orange dot is the prediction for 100 m². The blue dots are the actual training houses. The line does not pass exactly through every dot.*
 
#### What happens when we change $w$ or $b$?
 
Changing the parameters gives us a different line, and therefore different predictions.
 
![Left: three lines with different weights have different slopes. Right: three lines with different biases are shifted up or down but stay parallel](images/02_weight_and_bias.png)
 
*Figure 2. Left: a larger weight makes the line steeper. Right: a larger bias moves the whole line upward without changing its slope.*
 
For a 100 m² house:
 
| Weight $w$ | Bias $b$ | Prediction $\hat{y} = 100w + b$ |
|---|---|---|
| 1,000 | 50,000 | 150,000 |
| 2,000 | 50,000 | 250,000 |
| 3,000 | 50,000 | 350,000 |
| 2,000 | 0 | 200,000 |
| 2,000 | 150,000 | 350,000 |
 
**Training is the search for the best pair $(w, b)$.** Out of all the lines we could draw, which one matches the training houses best?
 
> **Takeaway.** $\hat{y} = wx + b$ is a straight line. The weight controls the slope, the bias shifts the line vertically, and the output is a prediction that can differ from the real value.
 
---
 
### 4. Actual Values vs. Predicted Values
 
For every training house we have two numbers:
 
- the **actual value** $y$: the real price, taken from the data
- the **predicted value** $\hat{y}$: what the model says the price should be
 
Our model so far is $\hat{y} = 2000x + 50000$. Here are its predictions for the five training houses:
 
| House | Area $x$ (m²) | Actual $y$ | Predicted $\hat{y} = 2000x + 50000$ |
|---|---|---|---|
| 1 | 50 | 160,000 | 150,000 |
| 2 | 80 | 200,000 | 210,000 |
| 3 | 100 | 250,000 | 250,000 |
| 4 | 120 | 310,000 | 290,000 |
| 5 | 150 | 330,000 | 350,000 |
 
#### Residuals
 
The **residual** (also called the prediction error) of house $i$ is the actual value minus the predicted value:
 
$$e_i = y_i - \hat{y}_i$$
 
| House | Actual $y$ | Predicted $\hat{y}$ | Residual $e = y - \hat{y}$ | Meaning |
|---|---|---|---|---|
| 1 | 160,000 | 150,000 | **+10,000** | Positive: the model **under**-estimated |
| 2 | 200,000 | 210,000 | **-10,000** | Negative: the model **over**-estimated |
| 3 | 250,000 | 250,000 | **0** | Zero: a perfect prediction |
| 4 | 310,000 | 290,000 | **+20,000** | Positive: under-estimated |
| 5 | 330,000 | 350,000 | **-20,000** | Negative: over-estimated |
 
How to read the sign:
 
- **Positive residual** ($y > \hat{y}$): the real price is higher than predicted. The line is *below* the point.
- **Negative residual** ($y < \hat{y}$): the real price is lower than predicted. The line is *above* the point.
- **Zero residual** ($y = \hat{y}$): the line passes exactly through the point.
 
![Five houses with vertical red segments from each point to the regression line, labelled with their residuals](images/03_residuals.png)
 
*Figure 3. A residual is the vertical distance between an actual data point (blue) and the model's prediction on the line (orange square). The sign tells us whether the point is above or below the line.*
 
> **Takeaway.** The residual $e_i = y_i - \hat{y}_i$ measures how wrong the model is for one house. Training will try to make residuals small across the whole dataset. (Heads-up: later, in the gradient formulas, the error is written the other way round, $\hat{y}_i - y_i$. Section 14 explains why that is harmless.)
 
---
 
### 5. Why Do We Need Least Squares?
 
We now have five residuals: +10,000, -10,000, 0, +20,000, -20,000. We want a **single number** that tells us how bad the whole line is, so that we can compare different lines and pick the best one.
 
#### The naive idea: add the residuals
 
$$10{,}000 + (-10{,}000) + 0 + 20{,}000 + (-20{,}000) = 0$$
 
The sum is **zero**, which would suggest a perfect model, yet only one of the five predictions is exactly right! The positive and negative errors **cancel each other**. Adding raw residuals is therefore not a reliable way to measure error.
 
#### The fix: square the residuals
 
Squaring turns every error into a non-negative number, so errors can no longer cancel. This gives the **Sum of Squared Errors (SSE)**:
 
$$\text{SSE} = \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$
 
Read it from the inside out: take each residual, square it, then add the results for all $m$ houses ($\Sigma$ means "sum of").
 
| House | Residual $e_i$ | Squared residual $e_i^2$ |
|---|---|---|
| 1 | +10,000 | 100,000,000 |
| 2 | -10,000 | 100,000,000 |
| 3 | 0 | 0 |
| 4 | +20,000 | 400,000,000 |
| 5 | -20,000 | 400,000,000 |
| | **SSE** | **1,000,000,000** |
 
Now the total is large and positive, which correctly says "this line makes errors".
 
![Left: raw residuals as bars above and below zero, summing to zero. Right: squared residuals as bars, all positive](images/04_residuals_vs_squared.png)
 
*Figure 4. Left: the raw residuals add up to 0 because they cancel. Right: squared residuals are all non-negative, so nothing cancels and large errors stand out.*
 
#### Why squaring is a good choice
 
1. **No cancellation.** $(+10{,}000)^2$ and $(-10{,}000)^2$ are both 100,000,000.
2. **Large errors are punished more.** An error of 10,000 costs 100,000,000, but an error of 20,000 (twice as big) costs 400,000,000, which is *four times* as much. The model is pushed hard to avoid big mistakes.
3. **It is smooth.** The squared error has a nice derivative everywhere, which is what Gradient Descent needs (Part 2).
 
(Another option would be to add absolute values $|e_i|$. That also avoids cancellation, but it is less smooth. Squared errors are the standard choice for Linear Regression.)
 
The method of choosing the line that makes the sum of squared errors as small as possible is called **Least Squares**.
 
#### Mean Squared Error (MSE)
 
SSE grows with the number of houses: 1,000 houses will almost always have a larger SSE than 5 houses, even for an equally good model. Dividing by the number of houses $m$ gives the **average** squared error:
 
$$\text{MSE} = \frac{1}{m} \sum_{i=1}^{m} (y_i - \hat{y}_i)^2$$
 
For our example: $\text{MSE} = 1{,}000{,}000{,}000 / 5 = 200{,}000{,}000$ MAD².
 
(Some textbooks write $n$ for the number of samples. In this README $m$ always counts samples and $n$ counts features.)
 
#### SSE vs. MSE
 
$$\text{MSE} = \frac{\text{SSE}}{m} \qquad\Longleftrightarrow\qquad \text{SSE} = m \times \text{MSE}$$
 
| | SSE | MSE |
|---|---|---|
| Meaning | Total squared error | Average squared error per house |
| Depends on dataset size? | Yes (grows with $m$) | No |
| Best for | Seeing the total | Comparing datasets of different sizes |
 
**Do they lead to the same best line?** Yes. For a fixed dataset, $m$ is a constant. Dividing every SSE value by the same positive constant does not change which line has the smallest value. The lowest point of the SSE curve and the lowest point of the MSE curve are at the same parameters $w$ and $b$. Only the height of the curve changes.
 
> **Takeaway.** Raw residuals cancel, so we square them. SSE is the total of the squared residuals and MSE is their average. Both are minimised by the same parameters. Choosing parameters that minimise the squared error is the **Least Squares** criterion.
 
---
 
### 6. Understanding the Cost Function Graphically
 
Every possible pair $(w, b)$ is a different line. Every line gives different predictions, different residuals and therefore a different SSE. The SSE (or MSE) is a **function of the parameters**, which is why it is called the **cost function** (or **loss function**):
 
$$L(w, b) = \frac{1}{m}\sum_{i=1}^{m}\big(y_i - (w x_i + b)\big)^2$$
 
It takes a choice of parameters and returns one number: how bad that choice is. **Training = finding the parameters where this number is as small as possible.** From here on, $L$ denotes the MSE.
 
#### Comparing candidate lines
 
Same five houses, four different lines:
 
| Line | $w$ | $b$ | Predictions for 50, 80, 100, 120, 150 m² | SSE |
|---|---|---|---|---|
| Line A | 2,000 | 50,000 | 150,000; 210,000; 250,000; 290,000; 350,000 | 1,000,000,000 |
| Line B | 1,500 | 100,000 | 175,000; 220,000; 250,000; 280,000; 325,000 | 1,550,000,000 |
| Line C | 3,000 | 0 | 150,000; 240,000; 300,000; 360,000; 450,000 | 21,100,000,000 |
| Best fit | 1,844.83 | 65,517.24 | 157,759; 213,103; 250,000; 286,897; 342,241 | 860,344,828 |
 
Check Line B by hand: the predictions are 175,000, 220,000, 250,000, 280,000 and 325,000. The residuals are -15,000, -20,000, 0, +30,000 and +5,000. Their squares are 225,000,000, 400,000,000, 0, 900,000,000 and 25,000,000, which add up to 1,550,000,000.
 
![Left: the five houses with four candidate lines. Right: bar chart of each line's SSE, with the best line lowest](images/05_candidate_lines.png)
 
*Figure 5. Left: the data with four candidate lines. Right: the SSE of each line. Line C is steeper than the data and is very wrong (SSE 21.1 billion). Our earlier Line A is decent (1.00 billion), but the green line has a lower SSE (0.86 billion), so it fits better.*
 
The best line (green) has $w \approx 1{,}845$ and $b \approx 65{,}517$. Its SSE is smaller than every other line we tried. For one feature there is even a direct formula that finds it, but the goal of this README is to learn the general method (Gradient Descent) that also works when the direct approach is awkward.
 
#### The cost curve
 
Fix the bias at its best value and vary only the weight. Plotting the SSE against $w$ gives a smooth bowl:
 
![SSE plotted against the weight w is a U-shaped curve with one minimum](images/06_cost_curve.png)
 
*Figure 6. The cost as a function of the weight. There is one lowest point, and the further we are from it, the larger the cost. Finding that lowest point is the whole optimisation problem.*
 
#### The code behind Figures 5 and 6
 
These are excerpts from [`scripts/generate_figures.py`](scripts/generate_figures.py). The dataset and the colour constants are defined at the top of that file.
 
```python
area = np.array([50, 80, 100, 120, 150], dtype=float)                 # m^2
price = np.array([160_000, 200_000, 250_000, 310_000, 330_000], dtype=float)  # MAD
 
W0, B0 = 2000.0, 50_000.0   # the model from the README: 2,000 MAD/m^2 + 50,000 MAD
```
 
```python
def best_fit():
    """Closed-form least-squares fit for ONE feature (used only to draw the best line)."""
    w = np.sum((area - area.mean()) * (price - price.mean())) / np.sum((area - area.mean()) ** 2)
    b = price.mean() - w * area.mean()
    return w, b
 
 
def sse(w, b):
    return float(np.sum((price - (w * area + b)) ** 2))
```
 
`sse(w, b)` is the formula $\sum (y_i - \hat{y}_i)^2$ written in NumPy: predict with `w * area + b`, subtract from `price`, square, sum. `best_fit()` uses the direct one-feature formula, and is used only to draw the green line.
 
```python
def fig05_candidate_lines():
    w_best, b_best = best_fit()
    lines = [
        ("Line A: w=2000, b=50000", 2000, 50_000, ORANGE),
        ("Line B: w=1500, b=100000", 1500, 100_000, PURPLE),
        ("Line C: w=3000, b=0", 3000, 0, RED),
        (f"Best line: w={w_best:,.0f}, b={b_best:,.0f}", w_best, b_best, GREEN),
    ]
    xs = np.linspace(30, 170, 100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    a1.scatter(area, price, color=BLUE, s=60, zorder=4, label="Actual houses")
    for name, w, b, c in lines:
        lw = 3 if c == GREEN else 1.8
        a1.plot(xs, w * xs + b, color=c, lw=lw, label=f"{name}")
    a1.set_ylim(100_000, 480_000)
    a1.yaxis.set_major_formatter(fmt_mad)
    a1.set_xlabel("House area x (m²)")
    a1.set_ylabel("Price (thousand MAD)")
    a1.set_title("Different lines, different predictions")
    a1.legend(fontsize=8, loc="upper left")
 
    names = ["A", "B", "C", "Best"]
    vals = [sse(w, b) / 1e9 for _, w, b, _ in lines]
    bars = a2.bar(names, vals, color=[c for *_, c in lines])
    for bar, v in zip(bars, vals):
        a2.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center")
    a2.set_ylabel("SSE (billion MAD²)")
    a2.set_title("Total squared error of each line\n(lower is better)")
    a2.set_ylim(0, max(vals) * 1.12)
    save(fig, "05_candidate_lines.png")
```
 
> **Takeaway.** The cost function scores every possible line. Lines far from the data score badly, and the best line sits at the bottom of the bowl. Minimising the cost function is what "training" means. The next part answers: *how do we walk down to the bottom efficiently?*
 
---
 
## Part 2: Understanding Gradient Descent
 
### 7. Introduction to Gradient Descent
 
We now know *what* we want: the values of $w$ and $b$ that make the cost $L$ as small as possible. But how do we *find* them? Testing random lines (as we did in Section 6) does not scale, since there are infinitely many possible pairs.
 
**Gradient Descent** is an optimisation algorithm that improves the parameters **iteratively**: start with a guess, check which direction makes the loss smaller, take a small step in that direction, and repeat.
 
#### The hill analogy
 
Imagine you are standing on a hillside in thick fog and you want to reach the lowest point of the valley. You cannot see the valley, but you can feel the **slope of the ground under your feet**.
 
1. Feel which way the ground slopes downward.
2. Take a small step downhill.
3. Feel the slope again, and repeat.
 
If you keep doing this, you end up at the bottom. Gradient Descent does exactly the same thing: the "hill" is the cost function, your "position" is the current parameter value, and the "slope under your feet" is the **derivative**.
 
#### What is a derivative?
 
The **derivative** of a function at a point is the **slope of the function at that point**. It answers the question: *if I increase the input by a tiny amount, how much does the output change?*
 
We write the derivative of the loss $L$ with respect to the weight $w$ as
 
$$\frac{dL}{dw}$$
 
Take the toy loss $L(w) = (w-4)^2$. Its derivative (we will use it again in Section 9) is $\dfrac{dL}{dw} = 2(w-4)$.
 
A quick numerical feel for it. At $w = 8$ the derivative is $2(8-4) = 8$:
 
| $w$ | $L(w) = (w-4)^2$ |
|---|---|
| 8 | 16 |
| 8.001 | 16.008001 |
 
Increasing $w$ by 0.001 increased the loss by about 0.008, which is $8 \times 0.001$. So "derivative = 8" literally means "the loss grows about 8 times as fast as $w$ grows".
 
#### What does the sign of the derivative tell us?
 
| Derivative at the current point | What it means | Which way to move $w$ to reduce the loss |
|---|---|---|
| **Positive** (+) | The curve slopes **up** to the right. Increasing $w$ increases the loss | Move **left** (decrease $w$) |
| **Negative** (-) | The curve slopes **down** to the right. Increasing $w$ decreases the loss | Move **right** (increase $w$) |
| **Zero** (0) | The curve is flat here. A tiny change in $w$ barely changes the loss | Stay. We are at a **stationary point** (for our bowl-shaped loss, the bottom) |
 
![The curve L(w) = (w-4)^2 with tangent lines at w=8 (positive slope), w=1 (negative slope) and w=4 (zero slope)](images/07_derivative_sign.png)
 
*Figure 7. Tangent lines show the slope. At $w=8$ the slope is +8 (go left). At $w=1$ the slope is -6 (go right). At $w=4$ the slope is 0: the bottom of the bowl.*
 
> **Takeaway.** Gradient Descent walks downhill on the cost function. The derivative is the slope of the hill under our feet: its sign tells us which direction is downhill and its size tells us how steep the hill is.
 
---
 
### 8. The Gradient Descent Update Rule
 
Each step of Gradient Descent changes the weight with one rule:
 
$$w_{\text{new}} = w_{\text{old}} - \alpha \times \frac{dL}{dw}$$
 
| Part | Name | Meaning |
|---|---|---|
| $w_{\text{old}}$ | Current weight | Where we are standing now |
| $\alpha$ | Learning rate | A small positive number that controls **how big a step** we take (Section 10) |
| $\dfrac{dL}{dw}$ | Derivative of the loss with respect to the weight | The slope at the current position |
| $w_{\text{new}}$ | Updated weight | Where we move to |
 
#### Why do we *subtract* the derivative?
 
The derivative points in the direction in which the loss **increases**. We want the loss to **decrease**, so we go the **opposite** way. Subtracting does exactly that:
 
- Derivative **positive** (loss rises to the right) $\Rightarrow$ $-\alpha \times (\text{positive})$ is negative $\Rightarrow$ $w$ **decreases** (we move left).
- Derivative **negative** (loss rises to the left) $\Rightarrow$ $-\alpha \times (\text{negative})$ is positive $\Rightarrow$ $w$ **increases** (we move right).
 
Two examples with $L(w) = (w-4)^2$ and $\alpha = 0.1$:
 
| Start | Derivative $2(w-4)$ | Update | Result |
|---|---|---|---|
| $w = 8$ | $+8$ | $8 - 0.1 \times 8 = 7.2$ | Moved left, towards 4 |
| $w = 1$ | $-6$ | $1 - 0.1 \times (-6) = 1.6$ | Moved right, towards 4 |
 
In both cases we moved closer to the minimum at $w = 4$, and the update rule did it automatically.
 
#### Step size is automatic
 
The step is $\alpha \times$ derivative, so **steep slopes cause big steps and flat slopes cause small steps**. As we approach the bottom, the slope flattens, so the steps naturally shrink. That is why the algorithm slows down near the minimum instead of jumping over it (as long as $\alpha$ is reasonable).
 
> **Takeaway.** $w_{\text{new}} = w_{\text{old}} - \alpha \cdot \frac{dL}{dw}$ moves the weight against the slope, so the loss goes down. The learning rate $\alpha$ scales the step.
 
---
 
### 9. Numerical Gradient Descent Example
 
Let us run the algorithm by hand on a function simple enough to follow completely:
 
$$L(w) = (w-4)^2 \qquad\qquad \frac{dL}{dw} = 2(w-4)$$
 
We can see by inspection that the minimum is at $w = 4$ (the loss is 0 there). Pretend we do not know that and let Gradient Descent find it.
 
- Initial weight: $w = 10$
- Learning rate: $\alpha = 0.1$
 
#### The first three iterations step by step
 
**Iteration 1**
 
1. Derivative at $w = 10$: $2(10 - 4) = 12$
2. Update: $w_{\text{new}} = 10 - 0.1 \times 12 = 10 - 1.2 = 8.8$
3. Loss at the new weight: $(8.8 - 4)^2 = 4.8^2 = 23.04$
 
**Iteration 2**
 
1. Derivative at $w = 8.8$: $2(8.8 - 4) = 9.6$
2. Update: $w_{\text{new}} = 8.8 - 0.1 \times 9.6 = 8.8 - 0.96 = 7.84$
3. Loss: $(7.84 - 4)^2 = 3.84^2 = 14.7456$
 
**Iteration 3**
 
1. Derivative at $w = 7.84$: $2(7.84 - 4) = 7.68$
2. Update: $w_{\text{new}} = 7.84 - 0.1 \times 7.68 = 7.84 - 0.768 = 7.072$
3. Loss: $(7.072 - 4)^2 = 3.072^2 \approx 9.4372$
 
#### The full table
 
The *Loss* column is the loss at the **updated** weight. Before any update, the loss at $w = 10$ is $(10-4)^2 = 36$.
 
| Iteration | Current Weight | Derivative | Updated Weight | Loss |
|---|---|---|---|---|
| 1 | 10 | 12 | 8.8 | 23.04 |
| 2 | 8.8 | 9.6 | 7.84 | 14.7456 |
| 3 | 7.84 | 7.68 | 7.072 | 9.4372 |
| 4 | 7.072 | 6.144 | 6.4576 | 6.0398 |
| 5 | 6.4576 | 4.9152 | 5.9661 | 3.8655 |
| 6 | 5.9661 | 3.9322 | 5.5729 | 2.4739 |
| 7 | 5.5729 | 3.1457 | 5.2583 | 1.5833 |
| 8 | 5.2583 | 2.5166 | 5.0066 | 1.0133 |
| 9 | 5.0066 | 2.0133 | 4.8053 | 0.6485 |
| 10 | 4.8053 | 1.6106 | 4.6442 | 0.4151 |
 
Notice three things:
 
1. The weight moves steadily from 10 towards 4.
2. The derivative shrinks (12, 9.6, 7.68, ...), so the steps shrink too.
3. The loss falls at every iteration. Here the distance to the minimum, $w - 4$, is multiplied by exactly $1 - 2\alpha = 0.8$ at every step: 6, 4.8, 3.84, 3.072, ... That is why the weight approaches 4 smoothly but never overshoots it.
 
![Left: the parabola L(w) with gradient descent positions marked from w=10 towards the minimum at w=4. Right: loss versus iteration number, decreasing](images/08_gd_steps.png)
 
*Figure 8. Left: each orange dot is one position visited by Gradient Descent. The jumps get smaller as the slope flattens. Right: the loss falls at every iteration.*
 
The excerpt below is from [`scripts/generate_figures.py`](scripts/generate_figures.py). `gd_path` is the entire algorithm for this toy function, in four lines:
 
```python
def gd_path(w0, alpha, steps):
    ws = [w0]
    for _ in range(steps):
        ws.append(ws[-1] - alpha * 2 * (ws[-1] - 4))
    return np.array(ws)
```
 
```python
def fig08_gd_steps():
    L = lambda w: (w - 4) ** 2
    path = gd_path(10.0, 0.1, 10)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ws = np.linspace(0, 11, 300)
    a1.plot(ws, L(ws), color="black", lw=2, label=r"$L(w)=(w-4)^2$")
    a1.plot(path, L(path), color=ORANGE, lw=1, alpha=0.6)
    a1.scatter(path, L(path), color=ORANGE, s=45, zorder=3, label="Gradient descent positions")
    a1.scatter([path[0]], [L(path[0])], color=RED, s=110, zorder=4, label="Start: w = 10")
    a1.scatter([4], [0], color=GREEN, marker="*", s=260, zorder=4, label="Minimum: w = 4")
    for i in range(3):
        a1.annotate(f"w{i}", (path[i], L(path[i])), xytext=(6, 8), textcoords="offset points")
    a1.set_xlabel("Weight w")
    a1.set_ylabel("Loss L(w)")
    a1.set_title("Each step moves downhill, and the steps shrink")
    a1.legend()
 
    a2.plot(range(len(path)), L(path), marker="o", color=ORANGE)
    a2.set_xlabel("Iteration")
    a2.set_ylabel("Loss L(w)")
    a2.set_title("The loss decreases at every iteration")
    save(fig, "08_gd_steps.png")
```
 
> **Takeaway.** Gradient Descent is a loop: compute the slope, step against it, repeat. On a bowl-shaped loss the steps shrink naturally as we near the bottom.
 
---
 
### 10. Understanding the Learning Rate
 
The learning rate $\alpha$ is the *size of the step multiplier*. The direction comes from the derivative, but $\alpha$ decides how far we go along that direction.
 
We run the same function, $L(w) = (w-4)^2$ from $w = 10$, with different values of $\alpha$:
 
| Scenario | $\alpha$ | What happens |
|---|---|---|
| 1. Too small | 0.01 | Steps are tiny. The weight creeps towards 4, and after 30 iterations it is still far away |
| 2. Appropriate | 0.1 | Smooth, fast convergence |
| 3. Too large | 0.9 | Each step overshoots the minimum and lands on the other side. The weight **oscillates** around 4 while slowly settling |
| 3b. Far too large | 1.1 | Each overshoot is bigger than the last. The weight **diverges** and the loss explodes |
 
The weight at the first iterations:
 
| Iteration | $\alpha = 0.01$ | $\alpha = 0.1$ | $\alpha = 0.9$ | $\alpha = 1.1$ |
|---|---|---|---|---|
| 0 | 10 | 10 | 10 | 10 |
| 1 | 9.88 | 8.8 | -0.8 | -3.2 |
| 2 | 9.762 | 7.84 | 7.84 | 12.64 |
| 3 | 9.647 | 7.072 | 0.928 | -6.368 |
| 4 | 9.534 | 6.458 | 6.458 | 16.442 |
| 5 | 9.424 | 5.966 | 2.034 | -10.93 |
| 10 | 8.902 | 4.644 | 4.644 | 41.15 |
| 20 | 8.006 | 4.069 | 4.069 | 234.026 |
 
(Curiosity: the $\alpha = 0.9$ column visits the same values as $\alpha = 0.1$ on every second step, because $(-0.8)^2 = 0.8$. It simply bounces from side to side on the way instead of gliding.)
 
![Four columns, one per learning rate. Top row: the path on the parabola. Bottom row: loss versus iteration](images/09_learning_rates.png)
 
*Figure 9. Top: paths on the loss curve. Bottom: loss against iteration number. Too small a learning rate is slow, a good one converges quickly, a large one zig-zags across the minimum, and a far too large one escapes upward (note the logarithmic scale in the last panel).*
 
#### Why does this happen?
 
For this particular function, one update turns the distance to the minimum $(w - 4)$ into $(1 - 2\alpha)(w - 4)$. So the distance is multiplied by $(1-2\alpha)$ at every step:
 
| $\alpha$ | $1 - 2\alpha$ | Consequence |
|---|---|---|
| 0.01 | 0.98 | Positive and close to 1: shrinks very slowly |
| 0.1 | 0.8 | Positive and clearly below 1: shrinks smoothly |
| 0.9 | -0.8 | **Negative**: the sign flips, so we jump to the other side every time (oscillation). Its size is below 1, so the jumps shrink |
| 1.1 | -1.2 | Negative **and** larger than 1 in size: every jump is larger than the previous one (divergence) |
 
This exact formula belongs to this toy function. For real models the limit between "oscillates but settles" and "diverges" depends on the data, but the behaviour is always the same in spirit.
 
#### Practical rules of thumb
 
- Plot the loss against the iteration number (we will do that in Section 16).
- **Loss decreasing smoothly:** the learning rate is fine.
- **Loss decreasing but very slowly:** try a larger $\alpha$.
- **Loss going up, bouncing, or becoming `nan`/`inf`:** $\alpha$ is too large. Reduce it (for example by a factor of 3 to 10).
 
> **Takeaway.** The learning rate sets the step size. Too small wastes time, too large overshoots and may diverge. Picking it is a practical decision, guided by the loss curve.
 
---
 
### 11. Derivative vs. Gradient
 
So far the loss depended on **one** parameter, $w$, and a single derivative $\frac{dL}{dw}$ was enough. A real linear regression model has **at least two**: a weight $w$ and a bias $b$. Now the loss is a function of both, $L(w, b)$, so we need to know how the loss reacts to each of them.
 
#### Partial derivatives
 
A **partial derivative** answers: *how does the loss change if I nudge ONE parameter while holding all the others fixed?* It is written with a curly "d":
 
$$\frac{\partial L}{\partial w} \qquad\qquad \frac{\partial L}{\partial b}$$
 
- $\dfrac{\partial L}{\partial w}$: if I change only the weight, how fast does the loss change?
- $\dfrac{\partial L}{\partial b}$: if I change only the bias, how fast does the loss change?
 
Back to the hill: standing on a mountainside, the slope towards the east can be different from the slope towards the north. Each partial derivative is the slope along one "direction" (one parameter).
 
#### The gradient
 
The **gradient** is just the list of all the partial derivatives, kept together as a vector:
 
$$\nabla L = \begin{bmatrix} \dfrac{\partial L}{\partial w} \\[2mm] \dfrac{\partial L}{\partial b} \end{bmatrix}$$
 
| | Derivative | Gradient |
|---|---|---|
| Number of parameters | One | Two or more |
| What it is | One number (a slope) | A list of slopes, one per parameter |
| Example | $\frac{dL}{dw}$ | $\left[\frac{\partial L}{\partial w},\ \frac{\partial L}{\partial b}\right]$ |
 
The gradient points in the direction in which the loss **increases fastest**. Gradient Descent walks in the opposite direction. The update rule from Section 8 is simply applied to every parameter, using its own partial derivative:
 
$$w_{\text{new}} = w_{\text{old}} - \alpha \frac{\partial L}{\partial w} \qquad\qquad b_{\text{new}} = b_{\text{old}} - \alpha \frac{\partial L}{\partial b}$$
 
With one parameter the derivative **is** the gradient (a list of length one). That is why the two ideas are consistent.
 
#### A concrete example
 
Use the five houses in friendlier units: area in tens of m² and price in 100,000 MAD, so $x = (5, 8, 10, 12, 15)$ and $y = (1.6, 2.0, 2.5, 3.1, 3.3)$. Take the current parameters $w = 0.05$ and $b = 0.2$.
 
| House | $x$ | $y$ | $\hat{y} = 0.05x + 0.2$ | $\hat{y} - y$ | $(\hat{y} - y)\cdot x$ |
|---|---|---|---|---|---|
| 1 | 5 | 1.6 | 0.45 | -1.15 | -5.75 |
| 2 | 8 | 2.0 | 0.60 | -1.40 | -11.20 |
| 3 | 10 | 2.5 | 0.70 | -1.80 | -18.00 |
| 4 | 12 | 3.1 | 0.80 | -2.30 | -27.60 |
| 5 | 15 | 3.3 | 0.95 | -2.35 | -35.25 |
| Sum | | | | -9.00 | -97.80 |
 
For the MSE, the partial derivatives are $\frac{\partial L}{\partial w} = \frac{2}{m}\sum(\hat{y}-y)x$ and $\frac{\partial L}{\partial b} = \frac{2}{m}\sum(\hat{y}-y)$ (Section 14 explains where they come from). With $m = 5$:
 
$$\frac{\partial L}{\partial w} = \frac{2}{5} \times (-97.80) = -39.12 \qquad\qquad \frac{\partial L}{\partial b} = \frac{2}{5} \times (-9.00) = -3.60$$
 
Both are negative, so increasing both $w$ and $b$ lowers the loss. The weight's slope is about ten times steeper than the bias's slope, so the loss is far more sensitive to $w$. The reason is that $w$ gets multiplied by the area values (5 to 15) while $b$ is multiplied by 1. The picture below shows the loss as a landscape of contour lines (like a topographic map). Stepping against the gradient moves us downhill.
 
![Contour plot of the loss as a function of w and b with the current point, an arrow showing the negative gradient direction, and the minimum marked with a star](images/10_loss_surface.png)
 
*Figure 10. Contour lines connect parameter pairs with equal loss. The minimum is the star in the centre. The arrow is the negative gradient at the current point: it shows the steepest way downhill, which is not necessarily straight at the minimum (the valley is long and narrow).*
 
#### Why this matters for Multiple Linear Regression
 
With three features the model has four parameters: $w_1$, $w_2$, $w_3$ and $b$. Each one has its own partial derivative, so the gradient is a list of four numbers:
 
$$\nabla L = \left[\frac{\partial L}{\partial w_1},\ \frac{\partial L}{\partial w_2},\ \frac{\partial L}{\partial w_3},\ \frac{\partial L}{\partial b}\right]$$
 
Gradient Descent then updates all four at the same time. Section 14 shows this in detail.
 
> **Takeaway.** A derivative describes the slope for one parameter. When a model has many parameters, we use one partial derivative per parameter, and the list of them is the gradient. Gradient Descent moves all the parameters against the gradient.
 
---
 
## Part 3: From Simple to Multiple Linear Regression
 
### 12. Understanding Multiple Linear Regression
 
#### The limitation of using only the area
 
Area is a good predictor of price, but it is not the whole story. Look at two houses with exactly the same area:
 
| House | Area | Bedrooms | Bathrooms | Price |
|---|---|---|---|---|
| H2 | 120 m² | 3 | 2 | higher |
| H3 | 120 m² | 2 | 1 | lower |
 
A model that only sees "120 m²" must give them the same prediction, even though one has an extra bedroom and an extra bathroom. To make better predictions we give the model **more information**: several input features instead of one.
 
We will use three features:
 
- $x_1$ = area (m²)
- $x_2$ = number of bedrooms
- $x_3$ = number of bathrooms
 
#### The model
 
$$\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$$
 
This is the same idea as before, extended: **every feature gets its own weight, then everything is added together with the bias.**
 
| Part | Meaning |
|---|---|
| $x_1, x_2, x_3$ | The three input features of one house |
| $w_1, w_2, w_3$ | One weight per feature |
| $b$ | The bias (a single baseline value, independent of the features) |
| $\hat{y}$ | The final predicted price |
 
**Why does every feature need its own weight?** Because features do not have the same effect on the price. An extra square metre adds a small amount, an extra bedroom adds a lot more. One shared weight could not express that. Each weight says: *"how much does the prediction change when this feature increases by 1 and all the other features stay the same?"* Each weight therefore sets how much its feature **contributes** to the prediction.
 
The **bias** is the baseline: what the model predicts before any feature contributes anything (all features equal to zero).
 
The model **combines all the feature contributions into one final prediction** by adding them up:
 
$$\hat{y} = \underbrace{w_1 x_1}_{\text{area part}} + \underbrace{w_2 x_2}_{\text{bedroom part}} + \underbrace{w_3 x_3}_{\text{bathroom part}} + \underbrace{b}_{\text{baseline}}$$
 
#### A numerical example
 
> **Important.** The weights below are **illustrative values chosen for teaching**. They are *not* learned from a real dataset. In Section 16 we will learn weights from data.
 
| Parameter | Value | Unit |
|---|---|---|
| $w_1$ (area) | 8,000 | MAD per m² |
| $w_2$ (bedrooms) | 40,000 | MAD per bedroom |
| $w_3$ (bathrooms) | 25,000 | MAD per bathroom |
| $b$ (bias) | 100,000 | MAD |
 
House: **120 m², 3 bedrooms, 2 bathrooms**.
 
**Step 1. Each feature's contribution**
 
| Feature | Value | Weight | Contribution (value × weight) |
|---|---|---|---|
| Area | 120 | 8,000 | 960,000 |
| Bedrooms | 3 | 40,000 | 120,000 |
| Bathrooms | 2 | 25,000 | 50,000 |
| Bias | | | 100,000 |
 
**Step 2. Add everything**
 
$$\hat{y} = 960{,}000 + 120{,}000 + 50{,}000 + 100{,}000 = 1{,}230{,}000 \text{ MAD}$$
 
```mermaid
flowchart LR
    A["Area: 120 m² × 8,000 = 960,000"] --> S(("sum"))
    B["Bedrooms: 3 × 40,000 = 120,000"] --> S
    C["Bathrooms: 2 × 25,000 = 50,000"] --> S
    D["Bias = 100,000"] --> S
    S --> P["Predicted price = 1,230,000 MAD"]
```
 
*Visualization A. Each feature is multiplied by its weight, and the contributions are summed with the bias to give one prediction.*
 
#### Changing one feature at a time
 
Start from the house above (1,230,000 MAD) and change **one** feature while keeping the others fixed:
 
| Change | New house (area, bedrooms, bathrooms) | New prediction | Difference |
|---|---|---|---|
| Original | (120, 3, 2) | 1,230,000 | |
| Area +10 m² | (130, 3, 2) | 1,310,000 | +80,000 ($= 10 \times 8{,}000$) |
| One more bedroom | (120, 4, 2) | 1,270,000 | +40,000 ($= 1 \times 40{,}000$) |
| One more bathroom | (120, 3, 3) | 1,255,000 | +25,000 ($= 1 \times 25{,}000$) |
 
The difference is always *(change in the feature) × (its weight)*. That is the precise meaning of a weight: **the change in the prediction per unit change in that feature, with the other features held constant.**
 
#### Visualization B: comparing different houses
 
The same model applied to five different houses:
 
| House | Area (m²) | Bedrooms | Bathrooms | Area part | Bedroom part | Bathroom part | Bias | **Prediction (MAD)** |
|---|---|---|---|---|---|---|---|---|
| H1 | 80 | 2 | 1 | 640,000 | 80,000 | 25,000 | 100,000 | **845,000** |
| H2 | 120 | 3 | 2 | 960,000 | 120,000 | 50,000 | 100,000 | **1,230,000** |
| H3 | 120 | 2 | 1 | 960,000 | 80,000 | 25,000 | 100,000 | **1,165,000** |
| H4 | 150 | 4 | 3 | 1,200,000 | 160,000 | 75,000 | 100,000 | **1,535,000** |
| H5 | 60 | 1 | 1 | 480,000 | 40,000 | 25,000 | 100,000 | **645,000** |
 
H2 and H3 have the same area, but the model now gives them different predictions (1,230,000 vs 1,165,000), which an area-only model could never do.
 
![Stacked bars for five houses, each bar made of bias, area, bedroom and bathroom contributions, with the total labelled on top](images/11_house_predictions.png)
 
*Figure 11. Every prediction is a stack of contributions. The same four weights and the bias produce a different total for each house because the feature values differ.*
 
#### Visualization C: feature contribution chart
 
For the house with 120 m², 3 bedrooms and 2 bathrooms:
 
![Waterfall style bar chart: bias 100,000 then area 960,000 then bedrooms 120,000 then bathrooms 50,000 adding up to 1,230,000](images/12_feature_contributions.png)
 
*Figure 12. The contributions add up from the baseline to the final prediction.*
 
What the chart tells us: **the area contributes the most** to this prediction (960,000 of 1,230,000), even though the *weight* of a bedroom (40,000) is much bigger than the weight of one square metre (8,000). The reason is that the house has 120 square metres but only 3 bedrooms. A feature's contribution is *value × weight*, not the weight alone. We will come back to this in Section 19.
 
> **Takeaway.** Multiple Linear Regression gives each feature its own weight, multiplies, and sums everything together with the bias. A weight is the change in prediction per unit of its feature with the other features fixed. Training will learn all the weights from data.
 
---
 
### 13. Understanding the Regression Plane
 
With **one** feature, the model $\hat{y} = wx + b$ is a **line** drawn in a 2D picture (feature on the horizontal axis, price on the vertical axis).
 
With **two** features, say area $x_1$ and bedrooms $x_2$, the model is $\hat{y} = w_1 x_1 + w_2 x_2 + b$, and the picture needs three axes: area, bedrooms and price. The set of all predictions forms a flat surface: a **plane**.
 
- The weight $w_1$ controls how the plane **tilts along the area axis**.
- The weight $w_2$ controls how it **tilts along the bedrooms axis**.
- The bias $b$ sets **its height** where both features are 0.
 
Each real house is a point floating near the plane. The vertical distance from each point to the plane is that house's residual, just like the vertical gaps to the line in Figure 3. **Training adjusts $w_1$, $w_2$ and $b$ to tilt and lift the plane until the points are, in total, as close to it as possible (least squares).**
 
![3D plot of house points scattered near a flat tilted plane, with area, bedrooms and price axes and a legend](images/13_regression_plane.png)
 
*Figure 13. Two features give a regression plane. The orange plane is the model, the blue points are houses, and the short red segments are residuals.*
 
**How this figure was made.** To keep the picture to three dimensions, we use two features. In the three-feature example from Section 12 we **hold the bathroom count constant at 2**. With $x_3 = 2$ fixed, the model becomes $\hat{y} = 8000\,x_1 + 40000\,x_2 + (25000 \times 2 + 100000)$, which is a plane over the area-bedrooms axes with a baseline of 150,000. The points are synthetic houses with 2 bathrooms scattered around that plane. (The code is in `generate_figures.py`. Section 16 will also train a two-feature plane from data.)
 
**More than two features.** With three features, the model describes a flat object in four dimensions (three feature axes plus price). With more, it is a flat object in even higher-dimensional space (a "hyperplane"). We cannot draw those, but nothing changes mathematically: still one weight per feature, still summing contributions, still minimising the squared error. The 2D line and the 3D plane are just the two cases we can see.
 
> **Takeaway.** One feature gives a line, two features give a plane, and more features give a higher-dimensional flat surface. In every case the model is "flat", and training moves it to get as close as possible to the data points.
 
---
 
## Part 4: Gradient Descent with Multiple Features
 
### 14. How Does Gradient Descent Work with Multiple Weights?
 
In Section 8 we updated one weight:
 
$$w_{\text{new}} = w_{\text{old}} - \alpha \frac{dL}{dw}$$
 
Now the model has three weights and a bias, so we need to optimise **four parameters**: $w_1$, $w_2$, $w_3$ and $b$.
 
#### One partial derivative per parameter
 
Each parameter influences the loss in its own way, so each needs its own slope:
 
| Partial derivative | Intuitive meaning |
|---|---|
| $\dfrac{\partial L}{\partial w_1}$ | If I change **only** the area weight, how does the loss change? |
| $\dfrac{\partial L}{\partial w_2}$ | If I change **only** the bedroom weight, how does the loss change? |
| $\dfrac{\partial L}{\partial w_3}$ | If I change **only** the bathroom weight, how does the loss change? |
| $\dfrac{\partial L}{\partial b}$ | If I change **only** the bias, how does the loss change? |
 
Gradient Descent then uses each of these to update its own parameter, **all at once**:
 
$$w_j^{\text{new}} = w_j^{\text{old}} - \alpha \frac{\partial L}{\partial w_j} \quad (j = 1, 2, 3) \qquad\qquad b^{\text{new}} = b^{\text{old}} - \alpha \frac{\partial L}{\partial b}$$
 
#### The gradients of the MSE
 
For a dataset of $m$ houses and the loss $L = \frac{1}{m}\sum_i (\hat{y}_i - y_i)^2$, the partial derivatives are:
 
$$\boxed{\frac{\partial L}{\partial w_j} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)\, x_{ij}} \qquad\qquad \boxed{\frac{\partial L}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)}$$
 
Do not memorise these. Read them piece by piece:
 
| Term | Meaning |
|---|---|
| $\hat{y}_i - y_i$ | The prediction error of house $i$ (the residual with the opposite sign: positive if the model **over**-predicted) |
| $x_{ij}$ | The value of feature $j$ for house $i$ |
| $(\hat{y}_i - y_i)\,x_{ij}$ | "Error times feature value". If the model is wrong on a house **and** that house has a large value of feature $j$, then weight $j$ was responsible for a large part of that error, so it gets a strong push |
| $\sum_{i=1}^{m}$ | Add this up over **all** houses (this is what makes it Batch Gradient Descent: every update looks at the whole dataset) |
| $\dfrac{1}{m}$ | Average over the houses (it comes from the MSE) |
| $2$ | Comes from differentiating the square: the derivative of $u^2$ is $2u$ |
 
The bias formula is the same but **without** $x_{ij}$. That is because the bias can be thought of as a weight attached to a feature that is always equal to 1.
 
**Where do these formulas come from?** The loss is $\frac{1}{m}\sum(\hat{y}_i - y_i)^2$, where $\hat{y}_i = w_1 x_{i1} + w_2 x_{i2} + w_3 x_{i3} + b$. Differentiating a square gives "2 times the inside", and then we multiply by how the inside changes when $w_j$ changes, which is $x_{ij}$ (and 1 for $b$). This is the chain rule; you do not need to master it now to use the result.
 
**About the sign.** In Section 4 we defined the residual as $y - \hat{y}$. Here the error is $\hat{y} - y$. They differ only by a minus sign. Squaring hides the sign in the loss, but in the gradient it matters, and $\hat{y} - y$ is the convention that makes "subtract the gradient" the right update. Keep the two in mind: *residual = actual - predicted*, *gradient error = predicted - actual*.
 
---
 
#### Numerical example: one complete Gradient Descent iteration
 
We use a small dataset of four houses. To keep the arithmetic readable, the units are rescaled: **area is in tens of m²** (so 8 means 80 m²) and **price is in units of 100,000 MAD** (so 8.5 means 850,000 MAD).
 
| House | $x_1$: area (tens of m²) | $x_2$: bedrooms | $x_3$: bathrooms | $y$: price (100,000 MAD) |
|---|---|---|---|---|
| 1 | 8 (80 m²) | 2 | 1 | 8.5 (850,000 MAD) |
| 2 | 12 (120 m²) | 3 | 2 | 12.5 (1,250,000 MAD) |
| 3 | 12 (120 m²) | 2 | 1 | 11.5 (1,150,000 MAD) |
| 4 | 15 (150 m²) | 4 | 3 | 15.5 (1,550,000 MAD) |
 
Settings: learning rate $\alpha = 0.001$ and $m = 4$ houses.
 
**Step 1. Initialise the parameters**
 
$$w_1 = 0,\quad w_2 = 0,\quad w_3 = 0,\quad b = 0$$
 
(Starting from zero is common. Any starting values would work.)
 
**Steps 2 to 5. Predictions, comparison, residuals and squared errors**
 
The prediction is $\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$. With all parameters 0, every prediction is 0.
 
| House | Actual $y$ | Predicted $\hat{y}$ | Residual $y - \hat{y}$ | Error $\hat{y} - y$ | Squared error |
|---|---|---|---|---|---|
| 1 | 8.5 | 0 | 8.5 | -8.5 | 72.25 |
| 2 | 12.5 | 0 | 12.5 | -12.5 | 156.25 |
| 3 | 11.5 | 0 | 11.5 | -11.5 | 132.25 |
| 4 | 15.5 | 0 | 15.5 | -15.5 | 240.25 |
| | | | | **Sum** | **601** |
 
**Step 6. MSE**
 
$$\text{MSE} = \frac{72.25 + 156.25 + 132.25 + 240.25}{4} = \frac{601}{4} = 150.25$$
 
**Steps 7 and 8. Partial derivatives for every weight and for the bias**
 
First compute, for every house, the error $\hat{y}_i - y_i$ times each feature value. For the bias, the "feature" is 1, so we just use the error.
 
| House | $\hat{y}_i - y_i$ | $\times\, x_1$ | $\times\, x_2$ | $\times\, x_3$ | $\times\, 1$ (bias) |
|---|---|---|---|---|---|
| 1 | -8.5 | -68 | -17 | -8.5 | -8.5 |
| 2 | -12.5 | -150 | -37.5 | -25 | -12.5 |
| 3 | -11.5 | -138 | -23 | -11.5 | -11.5 |
| 4 | -15.5 | -232.5 | -62 | -46.5 | -15.5 |
| **Sum** | | **-588.5** | **-139.5** | **-91.5** | **-48** |
 
Then multiply each sum by $\frac{2}{m} = \frac{2}{4} = 0.5$:
 
| Gradient | Sum from the table | $\times\, \frac{2}{m} = 0.5$ | Result |
|---|---|---|---|
| $\dfrac{\partial L}{\partial w_1}$ | -588.5 | -588.5 $\times$ 0.5 | **-294.25** |
| $\dfrac{\partial L}{\partial w_2}$ | -139.5 | -139.5 $\times$ 0.5 | **-69.75** |
| $\dfrac{\partial L}{\partial w_3}$ | -91.5 | -91.5 $\times$ 0.5 | **-45.75** |
| $\dfrac{\partial L}{\partial b}$ | -48 | -48 $\times$ 0.5 | **-24** |
 
All four are negative: the loss goes **down** if every parameter **increases**. The area weight has by far the biggest gradient, because the area values (8 to 15) are much larger than the bedroom and bathroom values, so a small change in $w_1$ affects the loss much more.
 
**Step 9. Update all parameters (simultaneously)**
 
$$\text{new value} = \text{old value} - \alpha \times \text{gradient}$$
 
| Parameter | Old value | Gradient | $\alpha \times$ gradient ($\alpha = 0.001$) | New value = old - ($\alpha \times$ gradient) |
|---|---|---|---|---|
| $w_1$ | 0 | -294.25 | -0.29425 | **0.29425** |
| $w_2$ | 0 | -69.75 | -0.06975 | **0.06975** |
| $w_3$ | 0 | -45.75 | -0.04575 | **0.04575** |
| $b$ | 0 | -24 | -0.024 | **0.024** |
 
(Why such a small $\alpha$? The gradients are in the hundreds. With $\alpha = 0.1$ the first step would make $w_1 = 0.1 \times 294.25 = 29.4$, which is wildly too big. The right $\alpha$ depends on the scale of the data. See Sections 10 and 16.)
 
**Step 10. New predictions and what changed**
 
| House | Actual $y$ | Old prediction | **New prediction** | Old error $\hat{y}-y$ | New error $\hat{y}-y$ | New squared error |
|---|---|---|---|---|---|---|
| 1 | 8.5 | 0 | **2.56325** | -8.5 | -5.93675 | 35.245 |
| 2 | 12.5 | 0 | **3.85575** | -12.5 | -8.64425 | 74.7231 |
| 3 | 11.5 | 0 | **3.74025** | -11.5 | -7.75975 | 60.2137 |
| 4 | 15.5 | 0 | **4.854** | -15.5 | -10.646 | 113.3373 |
| | | | | | **Sum** | **283.5191** |
| | | | | | **MSE = sum / 4** | **70.8798** |
 
What changed:
 
- All four parameters moved **upwards** (their gradients were negative), so every prediction went **up**, closer to the actual prices.
- The MSE dropped from **150.25** to **70.88** after a single iteration.
- The predictions are still far from the actual values, because one tiny step is not enough. Training repeats these ten steps many times. For this dataset and $\alpha = 0.001$, the MSE after 1, 2, 3, 5 and 10 iterations is:
 
| After this many iterations | MSE |
|---|---|
| 0 | 150.25 |
| 1 | 70.88 |
| 2 | 33.46 |
| 3 | 15.82 |
| 5 | 3.58 |
| 10 | 0.16 |
 
> **Takeaway.** With several parameters, Gradient Descent computes one partial derivative per parameter (from the same set of errors), and moves **all** parameters a small step against their own slopes at the same time. One iteration looks at the entire training set (that is "batch").
 
---
 
## Part 5: Matrix Representation
 
### 15. Understanding the Matrix Representation of Linear Regression
 
Computing predictions house by house is slow and clumsy. Matrices let us compute **all predictions with one operation**:
 
$$\hat{\mathbf{y}} = X\mathbf{w} + b$$
 
#### The data as a matrix
 
Take three houses and three features, and the weights from Section 12:
 
$$X = \begin{bmatrix} 80 & 2 & 1 \\ 120 & 3 & 2 \\ 150 & 4 & 3 \end{bmatrix} \qquad \mathbf{w} = \begin{bmatrix} 8000 \\ 40000 \\ 25000 \end{bmatrix} \qquad b = 100000$$
 
or, in symbols,
 
$$X = \begin{bmatrix} \text{area}_1 & \text{bedrooms}_1 & \text{bathrooms}_1 \\ \text{area}_2 & \text{bedrooms}_2 & \text{bathrooms}_2 \\ \text{area}_3 & \text{bedrooms}_3 & \text{bathrooms}_3 \end{bmatrix} \qquad \mathbf{w} = \begin{bmatrix} w_1 \\ w_2 \\ w_3 \end{bmatrix}$$
 
- **Each row of $X$ is one house** (one training example). Row 1 is the 80 m², 2-bedroom, 1-bathroom house.
- **Each column of $X$ is one feature.** Column 1 is the area of every house, column 2 is the bedrooms, column 3 is the bathrooms.
- **The weight vector $\mathbf{w}$** holds one weight per feature, in the same order as the columns.
- $b$ is a single number, shared by all houses.
 
#### Matrix dimensions
 
A matrix with $r$ rows and $c$ columns has dimensions $r \times c$.
 
| Object | Dimensions | Why |
|---|---|---|
| $X$ | $3 \times 3$ | 3 houses (rows) $\times$ 3 features (columns) |
| $\mathbf{w}$ | $3 \times 1$ | 3 weights, one per feature |
| $X\mathbf{w}$ | $3 \times 1$ | one number per house |
| $\hat{\mathbf{y}} = X\mathbf{w} + b$ | $3 \times 1$ | the bias is added to every entry |
 
**The rule.** To multiply an $(r \times c)$ matrix by a $(c \times k)$ matrix, the **inner dimensions must match** ($c$ and $c$). The result has the **outer** dimensions $(r \times k)$:
 
$$\underbrace{(3 \times 3)}_{X} \cdot \underbrace{(3 \times 1)}_{\mathbf{w}} \;\longrightarrow\; (3 \times 1)$$
 
**Why does the rule make sense?** Each prediction multiplies the house's three feature values by the three weights, so every row of $X$ must have exactly as many entries as there are weights. The matching inner dimension (3 features and 3 weights) guarantees that each row of $X$ can be paired with $\mathbf{w}$. If you had 2 weights and 3 features, the multiplication would be undefined, just as the model itself would be.
 
(In this example we have 3 houses and 3 features, so $X$ happens to be square. That is a coincidence. With 5 houses the matrix would be $5 \times 3$ and the result $5 \times 1$.)
 
#### The multiplication with numbers
 
Each entry of $X\mathbf{w}$ is a row of $X$ multiplied entry by entry with $\mathbf{w}$ and then summed (a **dot product**):
 
$$X\mathbf{w} = \begin{bmatrix} 80 \cdot 8000 + 2 \cdot 40000 + 1 \cdot 25000 \\ 120 \cdot 8000 + 3 \cdot 40000 + 2 \cdot 25000 \\ 150 \cdot 8000 + 4 \cdot 40000 + 3 \cdot 25000 \end{bmatrix} = \begin{bmatrix} 640000 + 80000 + 25000 \\ 960000 + 120000 + 50000 \\ 1200000 + 160000 + 75000 \end{bmatrix} = \begin{bmatrix} 745000 \\ 1130000 \\ 1435000 \end{bmatrix}$$
 
Now add the bias $b = 100{,}000$ to every entry:
 
$$\hat{\mathbf{y}} = \begin{bmatrix} 745000 \\ 1130000 \\ 1435000 \end{bmatrix} + 100000 = \begin{bmatrix} 845000 \\ 1230000 \\ 1535000 \end{bmatrix}$$
 
These are exactly the predictions for H1, H2 and H4 in Section 12. Nothing new is being computed. The matrix form is the same arithmetic organised so that **one multiplication handles every house at once**.
 
#### Why is this useful?
 
- **Compact.** One expression, $X\mathbf{w} + b$, works for 3 houses or 3 million houses, and for 3 features or 300.
- **Fast.** Libraries such as NumPy run matrix multiplication in optimised compiled code, much faster than a Python loop over houses.
- **Same code for every size.** The same line works whether the model has one feature or many. This is exactly how Section 16 will compute predictions.
 
> **Takeaway.** Stack the houses as rows of $X$ and the weights as a column $\mathbf{w}$. The product $X\mathbf{w}$ gives one prediction per house, provided the number of columns of $X$ equals the number of weights. Add the bias to every entry and the predictions are done.
 
---
 
## Part 6: Practical Python Implementation
 
### 16. Implementing Linear Regression from Scratch
 
Now we connect every formula to code. We use **only Python, NumPy and Matplotlib**, with no machine learning library, so every line is something you can trace back to a formula in this README.
 
The code blocks below are not separate snippets: they are consecutive parts of two complete scripts, [`scripts/simple_linear_regression.py`](scripts/simple_linear_regression.py) and [`scripts/multiple_linear_regression.py`](scripts/multiple_linear_regression.py). Run them from the repository root (`python scripts/simple_linear_regression.py`) and you get exactly the output and figures shown here.
 
#### The plan
 
Both implementations use the same four functions. Learning them once is enough.
 
| Function | Job | Formula |
|---|---|---|
| `predict()` | Compute predictions from inputs and parameters | $\hat{y} = wx + b$ or $\hat{\mathbf{y}} = X\mathbf{w} + b$ |
| `compute_loss()` | Measure the error | $L = \frac{1}{m}\sum(\hat{y}_i - y_i)^2$ |
| `compute_gradients()` | Compute the slope of the loss for every parameter | $\frac{\partial L}{\partial w_j}$ and $\frac{\partial L}{\partial b}$ |
| `train()` | Repeat: predict, compute gradients, update | $w \leftarrow w - \alpha\frac{\partial L}{\partial w}$ |
 
---
 
#### Implementation A: Simple Linear Regression
 
**Step 1. Create a small synthetic dataset.**
 
```python
from pathlib import Path
 
import numpy as np
import matplotlib.pyplot as plt
 
Path("images").mkdir(exist_ok=True)   # figures are saved here
```
 
```python
# --- Step 1: create a small synthetic dataset -------------------------------
# Units are chosen so the numbers stay small (see the README for why):
#   x = area in units of 100 m²        (0.5 means 50 m²)
#   y = price in units of 100,000 MAD  (2.5 means 250,000 MAD)
rng = np.random.default_rng(42)         # fixed seed -> same data every run
m = 30                                  # number of houses (training samples)
 
x = rng.uniform(0.5, 2.0, m)            # shape (30,)  one feature
true_weight, true_bias = 2.0, 0.5       # the "hidden truth" used to generate data
y = true_weight * x + true_bias + rng.normal(0, 0.15, m)   # add some noise
 
print("x shape:", x.shape, "| y shape:", y.shape)
```
 
Why the unusual units? With the area in raw m² (values around 100), the gradient for the weight would be huge compared with the gradient for the bias, and we would need a tiny learning rate and thousands of iterations. Expressing the area in hundreds of m² and the price in 100,000 MAD keeps all the numbers near 1. (Implementation B treats this problem properly with feature scaling.) The data is generated from a "hidden truth" $y = 2.0\,x + 0.5$ plus random noise, so we know what the answer should roughly be. In real life you never know the truth, you only have the data.
 
**Steps 3, 4 and 5. Prediction, loss and gradients.**
 
```python
# --- Step 3: prediction  ->  y_hat = w * x + b ------------------------------
def predict(x, weight, bias):
    return weight * x + bias
 
 
# --- Step 4: loss  ->  MSE = (1/m) * sum((y_hat - y)^2) ----------------------
def compute_loss(y, y_pred):
    return np.mean((y_pred - y) ** 2)
 
 
# --- Step 5: gradients of the MSE with respect to w and b -------------------
#   dL/dw = (2/m) * sum((y_hat - y) * x)
#   dL/db = (2/m) * sum( y_hat - y     )
def compute_gradients(x, y, weight, bias):
    m = len(x)
    y_pred = predict(x, weight, bias)
    error = y_pred - y                       # (y_hat - y) for every house
    dw = (2 / m) * np.sum(error * x)
    db = (2 / m) * np.sum(error)
    return dw, db
```
 
| Math | Python |
|---|---|
| $\hat{y} = wx + b$ | `weight * x + bias` |
| $(\hat{y}_i - y_i)$ for every house | `error = y_pred - y` (a NumPy array: one number per house) |
| $\text{MSE} = \frac{1}{m}\sum(\hat{y}_i - y_i)^2$ | `np.mean((y_pred - y) ** 2)` |
| $\frac{\partial L}{\partial w} = \frac{2}{m}\sum(\hat{y}_i - y_i)\,x_i$ | `(2 / m) * np.sum(error * x)` |
| $\frac{\partial L}{\partial b} = \frac{2}{m}\sum(\hat{y}_i - y_i)$ | `(2 / m) * np.sum(error)` |
 
NumPy performs operations on whole arrays at once. `error * x` multiplies the arrays **element by element** (house 1's error times house 1's area, and so on), `np.sum` then adds those 30 numbers: that is the $\sum$ sign.
 
**A sanity check for the gradient formula.**
 
```python
# Sanity check: compare our formula with a numerical estimate of the slope.
# (Nudge w a tiny bit and see how much the loss really changes.)
w_test, b_test, eps = 0.7, 0.3, 1e-6
dw, db = compute_gradients(x, y, w_test, b_test)
dw_numeric = (compute_loss(y, predict(x, w_test + eps, b_test))
              - compute_loss(y, predict(x, w_test - eps, b_test))) / (2 * eps)
db_numeric = (compute_loss(y, predict(x, w_test, b_test + eps))
              - compute_loss(y, predict(x, w_test, b_test - eps))) / (2 * eps)
print(f"dL/dw: formula = {dw:.6f}, numerical = {dw_numeric:.6f}")
print(f"dL/db: formula = {db:.6f}, numerical = {db_numeric:.6f}")
assert np.isclose(dw, dw_numeric, rtol=1e-4) and np.isclose(db, db_numeric, rtol=1e-4)
```
 
This nudges $w$ by a tiny $\pm 10^{-6}$ and measures how much the loss actually changes. The slope measured that way matches our formula, which is a nice confirmation that the maths is right. (This trick is called a numerical gradient check and is handy whenever you derive a gradient by hand.)
 
**Steps 2, 6 and 7. Initialise, update, repeat: Batch Gradient Descent.**
 
```python
# --- Steps 2, 6 and 7: initialise, update, repeat -----------------------------
def train(x, y, learning_rate, n_iterations):
    weight, bias = 0.0, 0.0                  # Step 2: start from zero
    loss_history = []
 
    for i in range(n_iterations):
        loss_history.append(compute_loss(y, predict(x, weight, bias)))
 
        dw, db = compute_gradients(x, y, weight, bias)   # gradients at current (w, b)
        weight = weight - learning_rate * dw             # w_new = w_old - alpha * dL/dw
        bias = bias - learning_rate * db                 # b_new = b_old - alpha * dL/db
 
    loss_history.append(compute_loss(y, predict(x, weight, bias)))   # loss after last update
    return weight, bias, loss_history
 
 
learning_rate = 0.1
n_iterations = 1000
weight, bias, loss_history = train(x, y, learning_rate, n_iterations)
 
print(f"\nLearned weight: {weight:.4f}   (true value used to make the data: {true_weight})")
print(f"Learned bias:   {bias:.4f}   (true value used to make the data: {true_bias})")
print(f"Loss at start: {loss_history[0]:.4f}  ->  loss at end: {loss_history[-1]:.4f}")
assert loss_history[-1] < loss_history[0]
 
# A cross-check using NumPy's built-in straight-line fit (a least-squares solver):
w_check, b_check = np.polyfit(x, y, 1)
print(f"np.polyfit check: weight = {w_check:.4f}, bias = {b_check:.4f}")
```
 
Line by line:
 
- `weight, bias = 0.0, 0.0`: initial parameters (Step 2).
- `compute_gradients(x, y, weight, bias)`: uses **all 30 houses** for each update, so this is *batch* gradient descent.
- `weight = weight - learning_rate * dw`: the update rule $w_{\text{new}} = w_{\text{old}} - \alpha\,\frac{\partial L}{\partial w}$.
- Both gradients are computed **before** either parameter changes, so the two updates use the same position on the loss surface.
- `loss_history` stores the loss at every iteration so we can plot it.
 
**Console output:**
 
```text
x shape: (30,) | y shape: (30,)
dL/dw: formula = -5.730259, numerical = -5.730259
dL/db: formula = -3.914768, numerical = -3.914768
 
Learned weight: 1.9853   (true value used to make the data: 2.0)
Learned bias:   0.5368   (true value used to make the data: 0.5)
Loss at start: 10.9693  ->  loss at end: 0.0140
np.polyfit check: weight = 1.9853, bias = 0.5368
```
 
The learned values match NumPy's direct least-squares fit (`np.polyfit`) to four decimals, so Gradient Descent really did find the least squares solution. They are not exactly the hidden truth (2.0 and 0.5), because the data contains noise.
 
**Steps 8 and 9. The learned line and the loss curve.**
 
```python
# --- Step 8: the learned regression line ------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
x_line = np.linspace(0.4, 2.1, 100)
ax.scatter(x, y, color="#1f77b4", label="Training data")
ax.plot(x_line, predict(x_line, weight, bias), color="#e07b00", lw=2.5,
        label=f"Learned line: y_hat = {weight:.2f}x + {bias:.2f}")
ax.set_xlabel("Area (units of 100 m²)")
ax.set_ylabel("Price (units of 100,000 MAD)")
ax.set_title("Implementation A: line learned by gradient descent")
ax.legend()
fig.savefig("images/impl_a_fit.png", dpi=150, bbox_inches="tight")
 
# --- Step 9: the loss over iterations ---------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(loss_history, color="#7b4fa3", lw=2)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE loss")
ax.set_title("Implementation A: loss during training")
ax.set_yscale("log")
fig.savefig("images/impl_a_loss.png", dpi=150, bbox_inches="tight")
plt.show()
```
 
![Scatter of the 30 training houses with the learned orange regression line through them](images/impl_a_fit.png)
 
*Figure 14. The line learned by Gradient Descent follows the cloud of points.*
 
![Training loss versus iteration on a logarithmic axis, dropping steeply and then flattening](images/impl_a_loss.png)
 
*Figure 15. The loss falls quickly at first and then flattens as the parameters approach the minimum (log scale on the vertical axis).*
 
---
 
#### Implementation B: Multiple Linear Regression
 
Now the same program with three features. The mathematical ideas are unchanged. What changes is that single numbers become arrays: one weight per feature.
 
**Step 1. Create a synthetic house-price dataset.**
 
```python
from pathlib import Path
 
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
 
Path("images").mkdir(exist_ok=True)   # figures are saved here
```
 
```python
# --- Step 1: create a synthetic house-price dataset -------------------------
rng = np.random.default_rng(7)
m = 40                                                   # number of houses
 
area = rng.uniform(50, 200, m)                           # m²
bedrooms = np.clip(np.round(area / 60 + rng.normal(0, 0.9, m)), 1, 5)
bathrooms = np.clip(np.round(area / 90 + rng.normal(0, 0.6, m)), 1, 3)
 
# The "hidden truth" that generates the prices (same illustrative values as README section 12)
true_weights = np.array([8000.0, 40000.0, 25000.0])      # MAD per m², per bedroom, per bathroom
true_bias = 100000.0                                     # MAD
 
X = np.column_stack([area, bedrooms, bathrooms])         # feature matrix, shape (40, 3)
y = X @ true_weights + true_bias + rng.normal(0, 40000, m)   # prices in MAD, shape (40,)
 
print("X shape:", X.shape, "| y shape:", y.shape)
print("First 3 houses (area, bedrooms, bathrooms):\n", X[:3])
```
 
- The prices are generated from the illustrative formula of Section 12 (8,000 per m², 40,000 per bedroom, 25,000 per bathroom, 100,000 bias) plus random noise. Larger houses tend to have more bedrooms and bathrooms, as in real life.
- `X = np.column_stack([area, bedrooms, bathrooms])` builds the feature matrix of Section 15: **one row per house, one column per feature**, shape `(40, 3)`.
- `y` has shape `(40,)`: one price per house.
- The code `X @ true_weights` is explained in a moment.
 
**Preprocessing: feature scaling (not hidden, but explained).**
 
```python
# --- Preprocessing: feature scaling (explained in the README) ----------------
# 1) Standardise each feature column: subtract its mean, divide by its std.
X_mean = X.mean(axis=0)                  # shape (3,)  one mean per feature
X_std = X.std(axis=0)                    # shape (3,)  one std per feature
X_scaled = (X - X_mean) / X_std          # NumPy broadcasts (3,) across all 40 rows
 
# 2) Express prices in units of 100,000 MAD so the numbers stay small.
PRICE_UNIT = 100_000
y_scaled = y / PRICE_UNIT
 
print("\nScaled feature means (should be ~0):", X_scaled.mean(axis=0).round(6))
print("Scaled feature stds  (should be  1):", X_scaled.std(axis=0).round(6))
```
 
Why scale? The features live on very different scales: the area is around 50 to 200, the bathrooms around 1 to 3. The loss is far more sensitive to the weight on the area than to the weight on the bathrooms, so one learning rate cannot suit all weights at once: a rate big enough to move the bathroom weight at a reasonable speed makes the area weight overshoot and diverge. **Standardisation** puts all features on a comparable scale: for each column we subtract its mean and divide by its standard deviation, giving a mean of 0 and a standard deviation of 1.
 
- `X.mean(axis=0)` computes the mean **down each column**, giving 3 numbers.
- `(X - X_mean) / X_std` subtracts a `(3,)` array from a `(40, 3)` array. NumPy **broadcasts** it: the same 3 numbers are applied to each of the 40 rows.
- We also divide the prices by 100,000, which keeps the loss and the gradients small. This is only a change of units.
 
We train on `X_scaled` and `y_scaled`, then convert the learned parameters back to real units afterwards.
 
**Steps 3 to 6. Prediction, loss and gradients with matrices.**
 
```python
# --- Step 3: prediction  ->  y_hat = X @ w + b -------------------------------
def predict(X, weights, bias):
    # (m, n_features) @ (n_features,)  ->  (m,)    then + bias for every house
    return X @ weights + bias
 
 
# --- Step 4: MSE loss ---------------------------------------------------------
def compute_loss(y, y_pred):
    return np.mean((y_pred - y) ** 2)
 
 
# --- Steps 5 and 6: gradients for every weight and for the bias -------------
#   dL/dw_j = (2/m) * sum((y_hat - y) * x_j)      for each feature j
#   dL/db   = (2/m) * sum( y_hat - y        )
def compute_gradients(X, y, weights, bias):
    m = X.shape[0]
    y_pred = predict(X, weights, bias)
    error = y_pred - y                       # shape (m,)
    dw = (2 / m) * (X.T @ error)             # (n_features, m) @ (m,) -> (n_features,)
    db = (2 / m) * np.sum(error)
    return dw, db
```
 
The key line is the prediction:
 
```python
y_pred = X @ weights + bias
```
 
| Math | Python |
|---|---|
| $\hat{\mathbf{y}} = X\mathbf{w} + b$ | `X @ weights + bias` |
| MSE | `np.mean((y_pred - y) ** 2)` |
| $\frac{\partial L}{\partial w_j} = \frac{2}{m}\sum_i (\hat{y}_i - y_i)\,x_{ij}$ for all $j$ at once | `(2 / m) * (X.T @ error)` |
| $\frac{\partial L}{\partial b} = \frac{2}{m}\sum_i (\hat{y}_i - y_i)$ | `(2 / m) * np.sum(error)` |
 
**Why `@`?** In Python, `@` is the **matrix multiplication** operator (the `*` operator would multiply arrays element by element, which is a different operation). `X @ weights` is exactly the product $X\mathbf{w}$ from Section 15.
 
**Shapes, step by step.** For our data, $m = 40$ houses and 3 features:
 
| Expression | Shape | Meaning |
|---|---|---|
| `X` | `(40, 3)` | 40 houses, 3 features |
| `weights` | `(3,)` | 3 weights |
| `X @ weights` | `(40,)` | `(40, 3) @ (3,)`: the inner sizes (3 and 3) match, the result has the outer size 40 |
| `bias` | a single number | broadcast: added to all 40 predictions |
| `error = y_pred - y` | `(40,)` | one error per house |
| `X.T` | `(3, 40)` | the transpose: rows and columns swapped |
| `X.T @ error` | `(3,)` | `(3, 40) @ (40,)`: one number per feature |
 
**Why is `X.T @ error` the gradient?** The formula needs, for each feature $j$, the sum over houses of $\text{error}_i \times x_{ij}$. That is a row of $X^T$ (which is column $j$ of $X$) multiplied entry by entry with the error vector and summed, which is a dot product. Doing it for all features at once is the single product `X.T @ error`. The next block proves it by comparing against the explicit loop:
 
```python
# Check: the matrix form X.T @ error equals the "one weight at a time" formula.
w_test, b_test = np.array([0.1, -0.2, 0.3]), 0.5
dw, db = compute_gradients(X_scaled, y_scaled, w_test, b_test)
error = predict(X_scaled, w_test, b_test) - y_scaled
dw_loop = np.array([(2 / m) * np.sum(error * X_scaled[:, j]) for j in range(3)])
print("\nMatrix gradient:", dw.round(6))
print("Loop gradient:  ", dw_loop.round(6))
assert np.allclose(dw, dw_loop)
```
 
**Steps 2, 7 and 8. Initialise and train.**
 
```python
# --- Steps 2, 7 and 8: initialise, update, repeat ------------------------------
def train(X, y, learning_rate, n_iterations):
    n_features = X.shape[1]
    weights = np.zeros(n_features)           # Step 2: one weight per feature, all 0
    bias = 0.0                               #         and a single bias
    loss_history = []
 
    for i in range(n_iterations):
        loss_history.append(compute_loss(y, predict(X, weights, bias)))
 
        dw, db = compute_gradients(X, y, weights, bias)
        weights = weights - learning_rate * dw          # all weights updated at once
        bias = bias - learning_rate * db
 
    loss_history.append(compute_loss(y, predict(X, weights, bias)))
    return weights, bias, loss_history
 
 
learning_rate = 0.1
n_iterations = 300
weights_s, bias_s, loss_history = train(X_scaled, y_scaled, learning_rate, n_iterations)
 
print(f"\nLoss at start: {loss_history[0]:.4f}  ->  loss at end: {loss_history[-1]:.4f}")
assert loss_history[-1] < loss_history[0]
assert all(a >= b - 1e-12 for a, b in zip(loss_history, loss_history[1:]))   # never goes up
```
 
This is the same loop as Implementation A. The only differences are that `weights` is now an array (`np.zeros(n_features)`) and the single line `weights - learning_rate * dw` updates **all weights at once**. The assertions at the end check that the loss went down and never increased.
 
**What would happen without scaling?** Same learning rate, raw features:
 
```python
# What would happen WITHOUT feature scaling? Same learning rate, raw features:
with np.errstate(all="ignore"):          # we expect overflow warnings, so silence them
    _, _, raw_losses = train(X, y_scaled, learning_rate, 8)
print("\nLoss with RAW features and alpha = 0.1, first iterations:")
print([f"{loss:.3g}" for loss in raw_losses])
```
 
The loss explodes: 155, then 1.7 billion, then 18 quadrillion... This is exactly the divergence of Section 10 (a learning rate too large *for this scale of data*). Scaling is not a cosmetic detail.
 
**Step 9. The learned parameters.**
 
```python
# --- Step 9: display the learned parameters (converted back to real units) ----
# The model learned on scaled data:  y_scaled = sum(w_s * (x - mean)/std) + b_s
# Re-expanding that formula gives weights and a bias for the ORIGINAL units:
weights = weights_s * PRICE_UNIT / X_std
bias = (bias_s - np.sum(weights_s * X_mean / X_std)) * PRICE_UNIT
 
names = ["area (MAD per m²)", "bedrooms (MAD each)", "bathrooms (MAD each)"]
print("\nLearned parameters in original units (MAD):")
for name, w_learned, w_true in zip(names, weights, true_weights):
    print(f"  {name:<22} learned = {w_learned:>10,.0f}   hidden truth = {w_true:>8,.0f}")
print(f"  {'bias (MAD)':<22} learned = {bias:>10,.0f}   hidden truth = {true_bias:>8,.0f}")
 
# Cross-check with NumPy's direct least-squares solver (no gradient descent involved):
A = np.column_stack([X, np.ones(m)])                  # extra column of 1s stands for the bias
solution = np.linalg.lstsq(A, y, rcond=None)[0]
print("\nnp.linalg.lstsq check:", solution.round(0))
print("Gradient descent:     ", np.append(weights, bias).round(0))
```
 
The model learned on scaled data, so its weights refer to "standard deviations of area" and "units of 100,000 MAD". To read them in real units we undo the scaling algebraically. Substituting $x_{\text{scaled}} = (x - \mu)/\sigma$ into the model and multiplying by 100,000 gives $w = w_{\text{scaled}} \times 100000 / \sigma$ and a corresponding bias, exactly the two lines in the code. As a cross-check we call NumPy's direct least-squares solver, which solves the same minimisation without any iteration.
 
**Step 10. Compare predictions with the actual prices.**
 
```python
# --- Step 10: compare predictions with actual prices -------------------------
y_pred = predict(X, weights, bias)                   # original units: X @ weights + bias
 
print("\n  area  bed  bath |     actual |  predicted |   residual")
for i in range(8):
    a, bd, ba = X[i]
    print(f"  {a:4.0f}  {bd:3.0f}  {ba:4.0f} | {y[i]:>10,.0f} | {y_pred[i]:>10,.0f} | {y[i] - y_pred[i]:>10,.0f}")
 
mse_mad = compute_loss(y, y_pred)
print(f"\nMSE in MAD²: {mse_mad:,.0f}   (square root = {np.sqrt(mse_mad):,.0f} MAD, a typical error size)")
```
 
**Console output:**
 
```text
X shape: (40, 3) | y shape: (40,)
First 3 houses (area, bedrooms, bathrooms):
 [[143.76431999   2.           3.        ]
 [184.58207015   3.           2.        ]
 [166.35285354   3.           2.        ]]
 
Scaled feature means (should be ~0): [-0. -0. -0.]
Scaled feature stds  (should be  1): [1. 1. 1.]
 
Matrix gradient: [-7.839019 -6.872362 -4.032271]
Loop gradient:   [-7.839019 -6.872362 -4.032271]
 
Loss at start: 154.9372  ->  loss at end: 0.1326
 
Loss with RAW features and alpha = 0.1, first iterations:
['155', '1.69e+09', '1.84e+16', '2.01e+23', '2.19e+30', '2.39e+37', '2.61e+44', '2.85e+51', '3.11e+58']
 
Learned parameters in original units (MAD):
  area (MAD per m²)      learned =      8,290   hidden truth =    8,000
  bedrooms (MAD each)    learned =     29,625   hidden truth =   40,000
  bathrooms (MAD each)   learned =     23,516   hidden truth =   25,000
  bias (MAD)             learned =     80,746   hidden truth =  100,000
 
np.linalg.lstsq check: [ 8291. 29614. 23513. 80738.]
Gradient descent:      [ 8290. 29625. 23516. 80746.]
 
  area  bed  bath |     actual |  predicted |   residual
   144    2     3 |  1,412,824 |  1,402,401 |     10,423
   185    3     2 |  1,750,229 |  1,746,904 |      3,325
   166    3     2 |  1,577,182 |  1,595,777 |    -18,595
    84    1     1 |    830,504 |    828,462 |      2,042
    95    2     1 |    885,290 |    951,302 |    -66,012
   181    4     2 |  1,713,008 |  1,747,105 |    -34,098
    51    1     1 |    585,832 |    554,952 |     30,880
   173    4     2 |  1,610,331 |  1,682,036 |    -71,705
 
MSE in MAD²: 1,326,077,909   (square root = 36,415 MAD, a typical error size)
 
Two-feature model: price = 8,455 * area + 29,776 * bedrooms + 93,427
```
 
How to read it:
 
- **Gradient Descent and `np.linalg.lstsq` agree** (to within about 10 MAD). Gradient Descent is a way of *reaching* the least squares solution that the solver computes directly.
- **The learned weights are close to, but not equal to, the hidden values.** The area weight is about 8,300 (truth 8,000). The bedroom weight is about 29,600 (truth 40,000). The reason is the noise in the prices and the fact that area and bedrooms rise together, so the data cannot tell perfectly which of the two caused a price change, and 40 houses is a small sample. This is normal: the model finds the best fit to *the data it sees*, not to the truth that generated it.
- **Even the best fit has residuals** (last column). The minimum loss does not mean perfect predictions (see Section 19).
 
**Steps 11 and 12. Plots: the loss, predicted vs actual, and the regression plane.**
 
```python
# --- Step 11: loss over iterations --------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(loss_history, color="#7b4fa3", lw=2)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE loss (price in units of 100,000 MAD)")
ax.set_title("Implementation B: loss during training")
ax.set_yscale("log")
fig.savefig("images/impl_b_loss.png", dpi=150, bbox_inches="tight")
 
# --- Predicted vs actual -------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
lims = [0, 2.4]
ax.plot(lims, lims, color="#7f7f7f", ls="--", label="Perfect prediction")
ax.scatter(y / 1e6, y_pred / 1e6, color="#1f77b4", label="Houses")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Actual price (million MAD)")
ax.set_ylabel("Predicted price (million MAD)")
ax.set_title("Implementation B: predicted vs actual prices")
ax.legend()
fig.savefig("images/impl_b_predictions.png", dpi=150, bbox_inches="tight")
```
 
![Training loss against iteration on a log scale, falling steeply then flattening](images/impl_b_loss.png)
 
*Figure 16. The loss decreases at every iteration and then levels off.*
 
![Scatter of predicted price against actual price lying close to the diagonal line of perfect prediction](images/impl_b_predictions.png)
 
*Figure 17. Points near the dashed diagonal are good predictions. Perfect predictions would lie exactly on it.*
 
Finally, the regression plane. To draw it in 3D we train a **two-feature** model (area and bedrooms) with the same `train()` function. Nothing in the code had to change, only the number of columns in `X`.
 
```python
# --- Step 12: a two-feature model (area + bedrooms) and its regression plane --
X2 = X[:, :2]                                        # keep only area and bedrooms
X2_mean, X2_std = X2.mean(axis=0), X2.std(axis=0)
X2_scaled = (X2 - X2_mean) / X2_std
 
w2_s, b2_s, loss2 = train(X2_scaled, y_scaled, learning_rate, n_iterations)
w2 = w2_s * PRICE_UNIT / X2_std                      # back to original units
b2 = (b2_s - np.sum(w2_s * X2_mean / X2_std)) * PRICE_UNIT
print(f"\nTwo-feature model: price = {w2[0]:,.0f} * area + {w2[1]:,.0f} * bedrooms + {b2:,.0f}")
 
area_grid, bed_grid = np.meshgrid(np.linspace(40, 210, 15), np.linspace(0.5, 5.5, 15))
plane = w2[0] * area_grid + w2[1] * bed_grid + b2    # predicted price at every grid point
pred2 = predict(X2, w2, b2)
 
fig = plt.figure(figsize=(8.5, 6.5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(area_grid, bed_grid, plane / 1e6, alpha=0.18, color="#e07b00", edgecolor="none")
ax.plot_wireframe(area_grid, bed_grid, plane / 1e6, rstride=2, cstride=2, color="#e07b00", lw=0.7, alpha=0.8)
ax.scatter(area, bedrooms, y / 1e6, color="#1f77b4", s=40, depthshade=False)
for a_i, b_i, y_i, p_i in zip(area, bedrooms, y, pred2):
    ax.plot([a_i, a_i], [b_i, b_i], [p_i / 1e6, y_i / 1e6], color="#c0392b", lw=1)
ax.set_xlabel("Area (m²)")
ax.set_ylabel("Bedrooms")
ax.set_zlabel("Price (million MAD)")
ax.set_title("Implementation B: regression plane learned from area and bedrooms")
ax.view_init(elev=25, azim=-120)
ax.legend(handles=[Patch(color="#e07b00", alpha=0.5, label="Regression plane (learned)"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=8, label="Actual houses"),
                   Line2D([0], [0], color="#c0392b", lw=1, label="Residuals")],
          loc="upper left")
fig.savefig("images/impl_b_plane.png", dpi=150, bbox_inches="tight")
plt.show()
```
 
![3D view of the learned regression plane over area and bedrooms with the 40 houses as points and residual segments](images/impl_b_plane.png)
 
*Figure 18. The plane learned by Gradient Descent from area and bedrooms. Houses lie above and below it because the price also depends on bathrooms (not in this model) and on noise.*
 
> **Takeaway.** Moving from one feature to many changed almost nothing in the algorithm. Scalars became arrays, `w * x` became `X @ weights`, and the gradient sum became `X.T @ error`. Feature scaling made one learning rate work for all weights. The result matches the direct least-squares solution.
 
---
 
## Part 7: Practical Exercises
 
### 17. Test Your Understanding
 
Work through these on paper (a calculator is fine) before looking at Part 8. They follow the order of the sections.
 
**Exercise 1. Predictions** (Section 3)
 
A model has weight $w = 3{,}000$ MAD per m² and bias $b = 20{,}000$ MAD.
 
- (a) What does it predict for a house of 85 m²?
- (b) What does it predict for a house of 120 m²?
 
**Exercise 2. Residuals** (Section 4)
 
For each pair, compute the residual $e = y - \hat{y}$ and say whether the model over-estimated, under-estimated or was exactly right.
 
- (a) actual 310,000 and predicted 290,000
- (b) actual 180,000 and predicted 195,000
- (c) actual 250,000 and predicted 250,000
 
**Exercise 3. Squared errors and SSE** (Section 5)
 
A model has $w = 2{,}000$ and $b = 50{,}000$. Four houses:
 
| House | Area (m²) | Actual price (MAD) |
|---|---|---|
| 1 | 60 | 175,000 |
| 2 | 90 | 225,000 |
| 3 | 110 | 270,000 |
| 4 | 140 | 320,000 |
 
Compute the predictions, the residuals, the squared errors and the SSE. What is the sum of the raw residuals, and why is it not a good measure of total error?
 
**Exercise 4. MSE** (Section 5)
 
- (a) Compute the MSE for the dataset of Exercise 3 and state how it relates to the SSE.
- (b) Now imagine every one of the four houses appears twice in the dataset (8 houses, same errors). What happens to the SSE and to the MSE? What does this tell you about the two measures?
 
**Exercise 5. Gradient Descent** (Sections 8 and 9)
 
Let $L(w) = (w-3)^2$, so $\dfrac{dL}{dw} = 2(w-3)$. Start at $w = 8$ with $\alpha = 0.25$. Compute the first two Gradient Descent updates and the loss after each (and the loss before the first).
 
**Exercise 6. Learning rate** (Section 10)
 
With the same function, start point ($w = 8$) as Exercise 5, perform **three** updates for each of $\alpha = 0.1$, $\alpha = 0.5$ and $\alpha = 1.1$. Describe the behaviour of each: slow convergence, immediate convergence or divergence?
 
**Exercise 7. Multiple Linear Regression** (Section 12)
 
Use the model $\hat{y} = 8000\,x_1 + 40000\,x_2 + 25000\,x_3 + 100000$ (area, bedrooms, bathrooms).
 
- (a) Predict the price of a house with 90 m², 2 bedrooms and 1 bathroom.
- (b) How much does the prediction change if the house has 3 bedrooms instead (everything else equal)?
 
**Exercise 8. Multiple parameters** (Section 14)
 
A model currently has $w_1 = 1.5$, $w_2 = 0.8$, $w_3 = 2.0$ and $b = 0.5$. At this point the gradients are
 
$$\frac{\partial L}{\partial w_1} = -12.0,\quad \frac{\partial L}{\partial w_2} = 4.0,\quad \frac{\partial L}{\partial w_3} = -2.5,\quad \frac{\partial L}{\partial b} = 6.0$$
 
With a learning rate $\alpha = 0.05$, compute the updated values of all four parameters. Which ones increase and which decrease, and why?
 
---
 
## Part 8: Solutions
 
### 18. Exercise Solutions
 
**Solution 1. Predictions**
 
Formula: $\hat{y} = wx + b$ with $w = 3000$ and $b = 20000$.
 
- (a) $x = 85$: $\hat{y} = 3000 \times 85 + 20000 = 255{,}000 + 20{,}000 = \mathbf{275{,}000}$ MAD.
- (b) $x = 120$: $\hat{y} = 3000 \times 120 + 20000 = 360{,}000 + 20{,}000 = \mathbf{380{,}000}$ MAD.
 
**Solution 2. Residuals**
 
Formula: $e = y - \hat{y}$.
 
- (a) $e = 310{,}000 - 290{,}000 = \mathbf{+20{,}000}$. Positive: the model **under-estimated** the price.
- (b) $e = 180{,}000 - 195{,}000 = \mathbf{-15{,}000}$. Negative: the model **over-estimated**.
- (c) $e = 250{,}000 - 250{,}000 = \mathbf{0}$. The prediction is exactly right.
 
**Solution 3. Squared errors and SSE**
 
Predictions with $\hat{y} = 2000x + 50000$:
 
| House | $x$ | Actual $y$ | Predicted $\hat{y}$ | Residual $y - \hat{y}$ | Squared error |
|---|---|---|---|---|---|
| 1 | 60 | 175,000 | $2000 \times 60 + 50000 = 170{,}000$ | +5,000 | 25,000,000 |
| 2 | 90 | 225,000 | $2000 \times 90 + 50000 = 230{,}000$ | -5,000 | 25,000,000 |
| 3 | 110 | 270,000 | $2000 \times 110 + 50000 = 270{,}000$ | 0 | 0 |
| 4 | 140 | 320,000 | $2000 \times 140 + 50000 = 330{,}000$ | -10,000 | 100,000,000 |
 
$$\text{SSE} = 25{,}000{,}000 + 25{,}000{,}000 + 0 + 100{,}000{,}000 = \mathbf{150{,}000{,}000}$$
 
The sum of the raw residuals is $5000 - 5000 + 0 - 10000 = -10{,}000$. That number understates the total error, because the +5,000 and -5,000 cancel each other, so it says nothing about how large the individual mistakes were. Squaring removes the cancellation, and the 10,000 error counts four times as much as a 5,000 error ($100{,}000{,}000$ vs $25{,}000{,}000$).
 
**Solution 4. MSE**
 
- (a) $\text{MSE} = \text{SSE}/m = 150{,}000{,}000 / 4 = \mathbf{37{,}500{,}000}$ MAD². The relationship is $\text{SSE} = m \times \text{MSE}$, that is $150{,}000{,}000 = 4 \times 37{,}500{,}000$.
- (b) With every house duplicated: $m = 8$ and $\text{SSE} = 2 \times 150{,}000{,}000 = \mathbf{300{,}000{,}000}$ (twice as large). $\text{MSE} = 300{,}000{,}000 / 8 = \mathbf{37{,}500{,}000}$ (unchanged). **SSE depends on the amount of data, MSE is an average and does not.** For the *same* dataset the two always rank parameter choices identically, since $m$ is a constant.
 
**Solution 5. Gradient Descent**
 
$L(w) = (w-3)^2$, $\dfrac{dL}{dw} = 2(w-3)$, start $w_0 = 8$, $\alpha = 0.25$.
 
- Loss before any update: $(8-3)^2 = 25$.
- **Update 1:** derivative $= 2(8-3) = 10$. $w_1 = 8 - 0.25 \times 10 = 8 - 2.5 = \mathbf{5.5}$. Loss: $(5.5-3)^2 = 2.5^2 = \mathbf{6.25}$.
- **Update 2:** derivative $= 2(5.5-3) = 5$. $w_2 = 5.5 - 0.25 \times 5 = 5.5 - 1.25 = \mathbf{4.25}$. Loss: $(4.25-3)^2 = 1.25^2 = \mathbf{1.5625}$.
 
The weight moves towards the minimum at $w=3$, the derivative halves each time (10, then 5), and the loss falls: 25, 6.25, 1.5625. (The distance to 3 is multiplied by $1 - 2\alpha = 0.5$ each step.)
 
**Solution 6. Learning rate**
 
Each update is $w \leftarrow w - \alpha \cdot 2(w-3)$, which multiplies the distance $(w-3)$ by $(1 - 2\alpha)$. Start: $w = 8$ (distance 5).
 
| $\alpha$ | $1-2\alpha$ | Update 1 | Update 2 | Update 3 |
|---|---|---|---|---|
| 0.1 | 0.8 | $8 - 0.1 \times 10 = 7$ | $7 - 0.1 \times 8 = 6.2$ | $6.2 - 0.1 \times 6.4 = 5.56$ |
| 0.5 | 0 | $8 - 0.5 \times 10 = 3$ | $3 - 0.5 \times 0 = 3$ | $3$ |
| 1.1 | -1.2 | $8 - 1.1 \times 10 = -3$ | $-3 - 1.1 \times (-12) = 10.2$ | $10.2 - 1.1 \times 14.4 = -5.64$ |
 
- $\alpha = 0.1$: distances from 3 are 4, 3.2, 2.56: **steady but slow convergence**.
- $\alpha = 0.5$: the very first step lands exactly on the minimum. This is a special case of this function: $1 - 2\alpha = 0$. After that the derivative is 0 and the weight stays put (**immediate convergence**).
- $\alpha = 1.1$: the weight jumps to the other side and farther away each time. Distances from 3 are 6, 7.2, 8.64: **divergence** (since $|1-2\alpha| = 1.2 > 1$).
 
**Solution 7. Multiple Linear Regression**
 
- (a) Contributions: area $8000 \times 90 = 720{,}000$; bedrooms $40000 \times 2 = 80{,}000$; bathrooms $25000 \times 1 = 25{,}000$; bias $100{,}000$. Total: $720{,}000 + 80{,}000 + 25{,}000 + 100{,}000 = \mathbf{925{,}000}$ MAD.
- (b) With 3 bedrooms, only the bedroom contribution changes: $40000 \times 3 = 120{,}000$ instead of $80{,}000$. The new prediction is $925{,}000 + 40{,}000 = \mathbf{965{,}000}$ MAD. The change is $+40{,}000$ = one extra bedroom $\times$ the bedroom weight, with all other features held constant.
 
**Solution 8. Multiple parameters**
 
Rule: $\text{new} = \text{old} - \alpha \times \text{gradient}$, with $\alpha = 0.05$.
 
| Parameter | Old | Gradient | $\alpha \times$ gradient | New |
|---|---|---|---|---|
| $w_1$ | 1.5 | -12.0 | -0.600 | $1.5 - (-0.600) = \mathbf{2.1}$ |
| $w_2$ | 0.8 | 4.0 | +0.200 | $0.8 - 0.200 = \mathbf{0.6}$ |
| $w_3$ | 2.0 | -2.5 | -0.125 | $2.0 - (-0.125) = \mathbf{2.125}$ |
| $b$ | 0.5 | 6.0 | +0.300 | $0.5 - 0.300 = \mathbf{0.2}$ |
 
Parameters with a **negative** gradient ($w_1$, $w_3$) **increase** (the loss falls when they grow). Parameters with a **positive** gradient ($w_2$, $b$) **decrease**. The biggest change is for $w_1$, which has the steepest slope. All four updates are computed from the *old* gradients and applied together.
 
---
 
## Part 9: Common Mistakes and Important Distinctions
 
### 19. Common Misunderstandings
 
**1. "A minimum loss means every prediction is perfect."**
No. The minimum of the loss is the *best available compromise* for the whole dataset. In Section 6 even the best line has an SSE of about 860 million, not 0, because no straight line passes through all five houses. And in Implementation B even the best weights leave residuals of tens of thousands of dirhams. "Minimum" means "smaller than for any other parameters", not "zero".
 
**2. "A derivative of zero means we have found the minimum."**
A zero derivative marks a **stationary point**: the curve is flat there. A flat point can be a minimum, a maximum, or a flat "shelf". For example, $f(w) = w^3$ has derivative 0 at $w=0$ but is going up on one side and down on the other, so it is not a minimum. We could say "the bottom of the bowl" for $L(w) = (w-4)^2$ only because we can see that this function is bowl-shaped. The MSE loss of linear regression is also bowl-shaped, which is why Gradient Descent is well behaved here. That is a property of this loss, not of every function.
 
**3. "Gradient Descent and Least Squares are the same thing."**
They answer different questions.
- **Least Squares** is a *criterion*: it defines what "best" means ("the parameters that minimise the sum of squared errors").
- **Gradient Descent** is an *algorithm*: one way of actually searching for the parameters that minimise a function.
 
Least squares can also be solved without Gradient Descent (we used `np.linalg.lstsq` as a cross-check), and Gradient Descent can minimise losses that are not least squares.
 
**4. "Minimising SSE and MSE give different answers."**
For a fixed dataset they give the **same optimal parameters**, because $\text{MSE} = \text{SSE}/m$ and $m$ is a constant. What does change is the *size* of the gradients: the SSE gradient is $m$ times the MSE gradient, so the same learning rate $\alpha$ takes steps $m$ times bigger with SSE. That is why we usually use MSE: the learning rate does not depend on how many houses we have.
 
**5. "Every Gradient Descent step looks at one house" or "at a few".**
In **Batch** Gradient Descent (the only version in this README), every update uses the **entire** training set: the sums $\sum_{i=1}^{m}$ in the gradient formulas run over all $m$ houses. One update = one full pass over the data. (Other versions use only part of the data per update. They are a separate topic and not covered here.)
 
**6. "A larger weight means a more important feature."**
Not necessarily. A weight is the change in prediction *per unit* of its feature, so it depends on the units. In Section 12 the bedroom weight (40,000) is five times the area weight (8,000), yet the area contributed *more* to the prediction (960,000 vs 120,000), because areas are numbers around 100 and bedrooms around 3. Measure the area in hundreds of m² and its weight becomes 800,000. Weights of features on different scales cannot be compared directly. Compare *contributions* (value × weight), or compare weights after the features have been put on the same scale (standardised).
 
**7. "The model knows the right weights."**
It does not. It starts with arbitrary values (zeros in our code) and **learns** them through training. If you stop training too early, the weights are still wrong. Section 14's single iteration only moved the parameters a tiny bit.
 
**8. "Update one parameter, recompute, then update the next."**
In Gradient Descent we compute **all** gradients at the current position and then update all parameters. If you update $w_1$ first and recompute the predictions before computing $w_2$'s gradient, you are not following the gradient any more. In the code, both gradients come from the same call to `compute_gradients` before any parameter changes.
 
**9. "A bigger learning rate always trains faster."**
Only up to a point. Beyond a certain size the steps overshoot, the loss bounces or explodes (Section 10 and the no-scaling demo in Section 16).
 
**10. "The weight tells me what *causes* the price."**
A weight describes how the *prediction* changes when a feature changes, with the others held fixed, within the patterns of the training data. It is a statement about the model, not necessarily about cause and effect in the real world. When features move together (bigger houses have more bedrooms), the data cannot cleanly separate their effects, which is why the learned bedroom weight in Section 16 (about 29,600) differs from the 40,000 used to generate the data.
 
**11. "Feature scaling is optional decoration."**
For Gradient Descent it often decides whether training works at all (see the no-scaling demo in Section 16). Scaling changes the numbers, not the underlying best-fit predictions. The learned weights can be converted back into the original units.
 
**12. "A low training loss means the model will predict new houses well."**
Not automatically. Everything here measured the error on the *training data* only. How a model behaves on houses it has never seen is a separate question that this README does not cover, so do not read the training loss as a guarantee about new data.
 
**13. "The loss is in dirhams."**
MSE is in MAD² (squared dirhams), because the errors are squared. That is why we only compare MSE values with each other, or look at their square root to get back to typical error sizes in MAD (we did this once in Section 16).
 
---
 
## Part 10: Final Revision Sheet
 
### 20. Quick Revision
 
#### Important definitions
 
| Term | Definition |
|---|---|
| **Linear Regression** | A model that predicts a number as a weighted sum of input features plus a bias. With one feature it is a straight line |
| **Feature** | An input variable used to make a prediction (area, bedrooms, ...). Symbol $x$ or $x_j$ |
| **Target** | The value we want to predict (the price). Symbol $y$ |
| **Weight** | A learned number multiplying a feature: the change in prediction per unit of that feature, others held fixed. Symbol $w$ or $w_j$ |
| **Bias** | A learned constant added to the prediction: the baseline, where the line crosses the vertical axis. Symbol $b$ |
| **Prediction** | The model's output for given inputs. Symbol $\hat{y}$ |
| **Residual** | Actual minus predicted: $e = y - \hat{y}$ |
| **Loss** | A number measuring how wrong the model is. Here: the squared-error based measure. Symbol $L$ |
| **Cost Function** | The loss viewed as a function of the parameters, $L(w, b)$ (usually the average loss over the dataset). In this README, loss and cost both mean the MSE |
| **Least Squares** | The criterion "choose the parameters that minimise the sum of squared errors" |
| **SSE** | Sum of Squared Errors: $\sum (y_i - \hat{y}_i)^2$ |
| **MSE** | Mean Squared Error: $\text{SSE}/m$, the average squared error |
| **Derivative** | The slope of a function at a point: how fast the output changes when the input changes |
| **Gradient** | The vector of partial derivatives with respect to all parameters. It points uphill. We move against it |
| **Learning Rate** | The step-size multiplier $\alpha$ in the update rule |
| **Batch Gradient Descent** | Gradient Descent where every update uses the whole training set |
| **Multiple Linear Regression** | Linear regression with more than one feature: $\hat{y} = w_1 x_1 + \dots + w_n x_n + b$ |
 
#### Essential equations
 
| Equation | What it says |
|---|---|
| $\hat{y} = wx + b$ | Simple linear regression: slope times input plus baseline |
| $\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ | Multiple linear regression: one weight per feature |
| $\hat{\mathbf{y}} = X\mathbf{w} + b$ | The same model for all houses at once. $X$ has shape $m \times n$, $\mathbf{w}$ has shape $n \times 1$ |
| $e_i = y_i - \hat{y}_i$ | Residual of house $i$ (actual minus predicted) |
| $\text{SSE} = \sum_{i=1}^{m}(y_i - \hat{y}_i)^2$ | Total squared error |
| $\text{MSE} = \frac{1}{m}\sum_{i=1}^{m}(y_i - \hat{y}_i)^2 = \frac{\text{SSE}}{m}$ | Average squared error (our loss $L$) |
| $\theta_{\text{new}} = \theta_{\text{old}} - \alpha \dfrac{\partial L}{\partial \theta}$ | Gradient Descent update for any parameter $\theta$ ($w_j$ or $b$) |
| $\dfrac{\partial L}{\partial w_j} = \dfrac{2}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)\,x_{ij}$ | MSE gradient for weight $j$ |
| $\dfrac{\partial L}{\partial b} = \dfrac{2}{m}\sum_{i=1}^{m}(\hat{y}_i - y_i)$ | MSE gradient for the bias |
| $\nabla_{\mathbf{w}} L = \dfrac{2}{m} X^{T}(\hat{\mathbf{y}} - \mathbf{y})$ | All weight gradients at once (the code line `(2 / m) * (X.T @ error)`) |
 
#### The complete Linear Regression workflow
 
```mermaid
flowchart TD
    A["1. Collect training data"] --> B["2. Identify features X and target y"]
    B --> C["3. Initialise parameters w and b"]
    C --> D["4. Generate predictions"]
    D --> E["5. Calculate prediction errors"]
    E --> F["6. Calculate the loss (MSE)"]
    F --> G["7. Calculate gradients"]
    G --> H["8. Update parameters"]
    H --> I{"9. Loss still decreasing and iterations left?"}
    I -- "yes: repeat" --> D
    I -- "no" --> J["10. Evaluate the learned model"]
```
 
1. **Collect training data**: houses with known prices.
2. **Identify input features and target**: area, bedrooms, bathrooms; price.
3. **Initialise parameters**: for instance all weights and the bias at 0. (With widely different feature scales, scale the features first.)
4. **Generate predictions**: `y_pred = X @ weights + bias`.
5. **Calculate prediction errors**: `error = y_pred - y`.
6. **Calculate the loss**: `np.mean(error ** 2)`.
7. **Calculate gradients**: `(2 / m) * (X.T @ error)` and `(2 / m) * np.sum(error)`.
8. **Update parameters**: `weights -= learning_rate * dw`, `bias -= learning_rate * db`.
9. **Repeat training**: steps 4 to 8, watching the loss curve.
10. **Evaluate the learned model**: look at residuals, predicted-vs-actual plots and the final loss. (Checking the model on houses it was not trained on is a further step this README does not cover.)
 
#### The relationship between Least Squares and Gradient Descent
 
| | Least Squares | Gradient Descent |
|---|---|---|
| Kind of thing | A **criterion** (an objective) | An **algorithm** (a procedure) |
| Question it answers | *What* should we minimise? | *How* do we find the minimum? |
| Answer for Linear Regression | The sum (or mean) of squared residuals | Repeatedly step against the gradient of that loss |
| Alternatives | Other objectives exist (for example absolute errors) | Other solvers exist (for example the direct solution that `np.linalg.lstsq` computes) |
 
They work together like this:
 
- **Least Squares defines the objective we want to minimise:** the loss $L(w,b)$, the average squared residual.
- **Gradient Descent is one method we can use to optimise the model parameters:** it reduces that loss step by step until it reaches (or gets very close to) the bottom.
 
In Section 16, Gradient Descent minimised the least-squares loss and ended at the same parameters as the direct solver, confirming that the two are different tools for the same job.
 
> **Final takeaway.** Define a model ($\hat{y} = X\mathbf{w} + b$), score it with a loss (squared errors), and improve it with an optimiser (gradient descent). Everything else in this README is detail about one of those three pieces.
 