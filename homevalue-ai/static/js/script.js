/* HomeValue AI – front-end behaviour */
(function () {
  "use strict";
  document.documentElement.classList.add("js");

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- Navbar: solid background after scrolling ---- */
  const nav = document.getElementById("mainNav");
  const onScroll = () => nav && nav.classList.toggle("scrolled", window.scrollY > 24);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  /* ---- Scroll reveal ---- */
  const revealEls = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !reduceMotion) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry, i) => {
        if (entry.isIntersecting) {
          setTimeout(() => entry.target.classList.add("in"), i * 70);
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12 });
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("in"));
  }

  /* ---- Auto-dismiss flash messages ---- */
  document.querySelectorAll(".flash-stack .alert").forEach((alert) => {
    setTimeout(() => {
      if (window.bootstrap && document.body.contains(alert)) {
        bootstrap.Alert.getOrCreateInstance(alert).close();
      }
    }, 7000);
  });

  /* ---- Prediction form: validation + loading overlay ---- */
  const form = document.getElementById("predictForm");
  const loader = document.getElementById("loader");

  const hideLoader = () => {
    if (loader) loader.hidden = true;
    const btn = document.getElementById("submitBtn");
    if (btn) btn.disabled = false;
  };
  // Back/forward cache can restore the page with the overlay still showing.
  window.addEventListener("pageshow", hideLoader);

  if (form) {
    const fields = Array.from(form.querySelectorAll("input.form-control"));

    // Human-friendly message for a field based on its HTML5 constraints.
    const messageFor = (input) => {
      const v = input.validity;
      if (v.valueMissing) return "This field is required.";
      if (v.badInput) return "Enter a valid number.";
      if (v.rangeUnderflow) return "Must be at least " + input.min + ".";
      if (v.rangeOverflow) return "Must be at most " + input.max + ".";
      if (v.stepMismatch) return input.dataset.type === "integer" ? "Enter a whole number." : "Enter a valid number.";
      return "Please enter a valid value.";
    };

    const check = (input) => {
      const ok = input.checkValidity();
      input.classList.toggle("is-invalid", !ok);
      const fb = input.parentElement.querySelector(".invalid-feedback");
      if (fb && !ok) fb.textContent = messageFor(input);
      return ok;
    };

    fields.forEach((input) => {
      // Clear a server-side error as soon as the user edits the field.
      input.addEventListener("input", () => {
        if (input.classList.contains("is-invalid")) check(input);
      });
      input.addEventListener("blur", () => { if (input.value !== "") check(input); });
    });

    form.addEventListener("submit", (event) => {
      let firstBad = null;
      fields.forEach((input) => { if (!check(input) && !firstBad) firstBad = input; });
      if (firstBad) {
        event.preventDefault();
        firstBad.focus({ preventScroll: true });
        firstBad.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "center" });
        return;
      }
      const btn = document.getElementById("submitBtn");
      if (btn) btn.disabled = true; // prevent double submission
      if (loader) loader.hidden = false;
    });

    form.addEventListener("reset", () => {
      // Wait for the browser to clear values, then clear error styling.
      setTimeout(() => fields.forEach((i) => i.classList.remove("is-invalid")), 0);
    });

    // Focus the first server-reported error, if any.
    const firstServerError = form.querySelector(".is-invalid");
    if (firstServerError) {
      firstServerError.focus({ preventScroll: true });
      firstServerError.scrollIntoView({ block: "center" });
    }
  }

  /* ---- Result page: count-up animation (final text is always the server value) ---- */
  const price = document.getElementById("resultPrice");
  if (price && !reduceMotion) {
    const finalText = price.textContent;
    const target = Number(price.dataset.value);
    const symbol = price.dataset.symbol || "";
    if (Number.isFinite(target) && target > 0) {
      const start = performance.now();
      const duration = 1200;
      const tick = (now) => {
        const t = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - t, 3);
        price.textContent = t < 1 ? symbol + Math.round(target * eased).toLocaleString("en-US") : finalText;
        if (t < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }
  }
})();
