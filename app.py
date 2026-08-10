"""
===========================================================
        HOUSE PRICE PREDICTION WEB APPLICATION
===========================================================

Framework:
    Flask

Machine Learning:
    Random Forest Regressor

Features:
    Area
    Bedrooms
    Bathrooms
    Stories
    Parking
    House Age
===========================================================
"""

from flask import (
    Flask,
    render_template,
    request
)

from src.config import create_directories

from src.predict import predict_price

from src.utils import (
    format_currency,
    validate_input
)


app = Flask(
    __name__
)


# Create required folders.
create_directories()


@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    prediction = None

    error = None

    if request.method == "POST":

        try:

            area = float(
                request.form["area"]
            )

            bedrooms = int(
                request.form["bedrooms"]
            )

            bathrooms = int(
                request.form["bathrooms"]
            )

            stories = int(
                request.form["stories"]
            )

            parking = int(
                request.form["parking"]
            )

            age = int(
                request.form["age"]
            )

            # Validate input.
            if not validate_input(
                area,
                bedrooms,
                bathrooms,
                stories,
                parking,
                age
            ):

                raise ValueError(
                    "Please enter valid positive values."
                )

            # Predict.
            price = predict_price(
                area,
                bedrooms,
                bathrooms,
                stories,
                parking,
                age
            )

            prediction = format_currency(
                price
            )

        except FileNotFoundError as exc:

            error = str(exc)

        except ValueError as exc:

            error = str(exc)

        except Exception as exc:

            error = (
                "An unexpected error occurred: "
                + str(exc)
            )

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
    