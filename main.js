(function () {
  "use strict";

  /* ---------------- Mobile navigation ---------------- */
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", function () {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
    navLinks.addEventListener("click", function (event) {
      if (event.target.tagName === "A") {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  /* ---------------- Sensitivity readout ---------------- */
  const sensitivity = document.getElementById("sensitivity");
  const sensValue = document.getElementById("sens-value");
  if (sensitivity && sensValue) {
    const sync = function () {
      sensValue.textContent = sensitivity.value;
    };
    sensitivity.addEventListener("input", sync);
    sync();
  }

  /* ---------------- Upload dropzone ---------------- */
  const form = document.getElementById("detect-form");
  const input = document.getElementById("image-input");
  const dropzone = document.getElementById("dropzone");
  const empty = document.getElementById("dropzone-empty");
  const preview = document.getElementById("preview");
  const clearBtn = document.getElementById("clear-image");
  const fileMeta = document.getElementById("file-meta");
  const formError = document.getElementById("form-error");
  const submitBtn = document.getElementById("submit-btn");

  const ALLOWED = /\.(png|jpe?g|tiff?|bmp|webp)$/i;
  const MAX_BYTES = 16 * 1024 * 1024;
  let previewUrl = null;

  function showError(message) {
    if (!formError) return;
    formError.textContent = message;
    formError.hidden = false;
  }

  function clearError() {
    if (!formError) return;
    formError.hidden = true;
    formError.textContent = "";
  }

  function resetFile() {
    if (input) input.value = "";
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    if (preview) {
      preview.hidden = true;
      preview.removeAttribute("src");
    }
    if (empty) empty.hidden = false;
    if (clearBtn) clearBtn.hidden = true;
    if (fileMeta) fileMeta.textContent = "";
  }

  function renderFile(file) {
    if (!file) {
      resetFile();
      return;
    }
    if (!ALLOWED.test(file.name)) {
      resetFile();
      showError("Unsupported file type. Use PNG, JPG, TIFF, BMP or WEBP.");
      return;
    }
    if (file.size > MAX_BYTES) {
      resetFile();
      showError("That image is larger than the 16 MB limit.");
      return;
    }

    clearError();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    if (preview) {
      preview.src = previewUrl;
      preview.hidden = false;
    }
    if (empty) empty.hidden = true;
    if (clearBtn) clearBtn.hidden = false;
    if (fileMeta) {
      fileMeta.textContent =
        file.name + " · " + (file.size / (1024 * 1024)).toFixed(2) + " MB";
    }
  }

  if (dropzone && input) {
    dropzone.addEventListener("click", function (event) {
      if (event.target.closest("#clear-image")) return;
      input.click();
    });

    dropzone.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        input.click();
      }
    });

    input.addEventListener("change", function () {
      renderFile(input.files && input.files[0]);
    });

    ["dragenter", "dragover"].forEach(function (name) {
      dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(function (name) {
      dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", function (event) {
      const files = event.dataTransfer && event.dataTransfer.files;
      if (!files || !files.length) return;
      input.files = files;
      renderFile(files[0]);
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      resetFile();
      clearError();
    });
  }

  if (form) {
    form.addEventListener("submit", function (event) {
      const isSample =
        event.submitter && event.submitter.dataset.sample === "1";

      if (!isSample && (!input || !input.files || !input.files.length)) {
        event.preventDefault();
        showError("Choose a thermal image first, or try the demo frame.");
        if (dropzone) dropzone.focus();
        return;
      }

      if (submitBtn && !isSample) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Analyzing…";
      }
    });
  }

  /* ---------------- Destructive action confirmation ---------------- */
  document.querySelectorAll("form[data-confirm]").forEach(function (element) {
    element.addEventListener("submit", function (event) {
      if (!window.confirm(element.dataset.confirm)) {
        event.preventDefault();
      }
    });
  });
})();
