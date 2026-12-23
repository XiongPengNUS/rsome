document.addEventListener("DOMContentLoaded", function () {
    const button = document.getElementById("rsome-theme-toggle");

    if (!button) return;

    const root = document.documentElement;

    function getCurrentMode() {
        return root.getAttribute("data-mode") === "dark"
            ? "dark"
            : "light";
    }

    function updateButton() {
        const isDark = getCurrentMode() === "dark";

        button.setAttribute(
            "aria-label",
            isDark ? "Switch to light mode" : "Switch to dark mode"
        );

        button.setAttribute(
            "title",
            isDark ? "Switch to light mode" : "Switch to dark mode"
        );

        const icon = button.querySelector("i");

        if (icon) {
            icon.className = isDark
                ? "fa-solid fa-moon"
                : "fa-solid fa-sun";
        }
    }

    button.addEventListener("click", function () {
        const nextMode = getCurrentMode() === "dark"
            ? "light"
            : "dark";

        root.setAttribute("data-mode", nextMode);

        try {
            localStorage.setItem("mode", nextMode);
        } catch (error) {
            console.warn(
                "Unable to save theme preference:",
                error
            );
        }

        updateButton();
    });

    updateButton();
});