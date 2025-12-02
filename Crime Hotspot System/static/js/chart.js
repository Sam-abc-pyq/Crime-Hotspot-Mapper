// charts.js
function renderCharts(type_counts, hourly) {
    const typeLabels = Object.keys(type_counts);
    const typeValues = Object.values(type_counts);

    new Chart(document.getElementById('typeChart'), {
        type: 'bar',
        data: {
            labels: typeLabels,
            datasets: [{ label: 'Count', data: typeValues }]
        }
    });

    const hourLabels = Object.keys(hourly);
    const hourValues = Object.values(hourly);

    new Chart(document.getElementById('hourChart'), {
        type: 'line',
        data: {
            labels: hourLabels,
            datasets: [{
                label: 'Incidents',
                data: hourValues,
                fill: true
            }]
        }
    });
}
