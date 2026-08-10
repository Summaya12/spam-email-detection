document.addEventListener(
    "DOMContentLoaded",
    function () {

        const form =
            document.querySelector("form");

        if (form) {

            form.addEventListener(
                "submit",
                function () {

                    const button =
                        document.querySelector(
                            ".predict-button"
                        );

                    if (button) {

                        button.textContent =
                            "Predicting...";

                        button.disabled = true;

                    }

                }
            );

        }

    }
);