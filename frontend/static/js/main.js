document.addEventListener("DOMContentLoaded", () => {
  // Sidebar mobile toggle
  const toggleBtn = document.getElementById("sidebarToggle");
  const sidebar = document.getElementById("appSidebar");
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("show");
    });
  }

  // Real-time BMI calculation on Prediction Form
  const heightInput = document.getElementById("height_cm");
  const weightInput = document.getElementById("weight_kg");
  const bmiDisplay = document.getElementById("bmiValue");
  const bmiBadge = document.getElementById("bmiCategoryBadge");

  function updateBMI() {
    if (!heightInput || !weightInput || !bmiDisplay || !bmiBadge) return;
    const h = parseFloat(heightInput.value);
    const w = parseFloat(weightInput.value);
    if (!h || !w || h <= 0 || w <= 0) {
      bmiDisplay.textContent = "--";
      bmiBadge.textContent = "Enter height & weight";
      bmiBadge.className = "badge bg-secondary";
      return;
    }
    const bmi = w / Math.pow(h / 100, 2);
    bmiDisplay.textContent = bmi.toFixed(1);

    let cat = "Normal";
    let cls = "badge bg-success";
    if (bmi < 18.5) {
      cat = "Underweight";
      cls = "badge bg-info text-dark";
    } else if (bmi < 25) {
      cat = "Normal";
      cls = "badge bg-success";
    } else if (bmi < 30) {
      cat = "Overweight";
      cls = "badge bg-warning text-dark";
    } else {
      cat = "Obese";
      cls = "badge bg-danger";
    }
    bmiBadge.textContent = cat;
    bmiBadge.className = cls;
  }

  if (heightInput && weightInput) {
    heightInput.addEventListener("input", updateBMI);
    weightInput.addEventListener("input", updateBMI);
    updateBMI();
  }

  // Prevent double-submit on Prediction Form
  const predForm = document.getElementById("predictionForm");
  if (predForm) {
    predForm.addEventListener("submit", () => {
      const btn = predForm.querySelector('button[type="submit"]');
      if (btn) {
        btn.disabled = true;
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin me-2"></i> Predicting...';
      }
    });
  }
});
