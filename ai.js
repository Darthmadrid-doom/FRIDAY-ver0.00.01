let trainingData = [];
for (let n = 0; n < 100; n++) {
    let y = Math.floor(Math.random() * 50);
    let x = Math.floor(Math.random() * 50);

    trainingData.push({
        inputs: [y / 100, x / 100],
        targets: (y + x) / 100
    });
}
let inputCount = trainingData[0].inputs.length;
let hiddenCount = 3;
let outputCount = 1;

let hiddenWeight = [
    [0.2, 0.4],
    [0.3, 0.5],
    [0.3, 0.5]
];

function leakyReLu(x) {
    return x > 0 ? x : 0.01 * x;
}

let epochs = 100000;
let rate = 0.0001;

let hiddenBias = [-0.5, 0.1, 0.2];

let outputWeights = [
    [0.4, -0.2, 0.5],
]
let outputBias = [
    0.1
]

let hiddenError = [];
let outputError = [];
let hiddenValues = [];
let outputValues = [];
let sumedError = 1;

function forward(data) {
    hiddenValues = [];
    outputValues = [];
    hiddenError = [];
    outputError = [];
    let input = data.inputs;
    for (let i = 0; i < hiddenCount; i++) {
        let sum = hiddenBias[i];
        for (let j = 0; j < inputCount; j++) {
            sum += input[j] * hiddenWeight[i][j];
        }
        hiddenValues.push(leakyReLu(sum));
    }

    for (let i = 0; i < outputCount; i++) {
        let sum = outputBias[i];
        for (let j = 0; j < hiddenCount; j++) {
            sum += hiddenValues[j] * outputWeights[i][j];
        }
        outputValues.push(sum);
    }
    return outputValues[0]
}

function backProp() {
    for (let i = 0; i < epochs; i++) {
        let totalLoss = 0;
        trainingData.forEach((data) => {
            hiddenValues = [];
            outputValues = [];
            forward(data);

            outputValues.forEach((out, j) => {
                outputError.push(out - data.targets);
                sumedError = outputError.reduce((sum, num) => sum + num);
            })

            hiddenValues.forEach((hid, j) => {
                hiddenError[j] = outputError[0] * outputWeights[0][j] * (hid > 0 ? 1 : 0.1);
            })

            for (let k = 0; k < outputCount; k++) {
                for (let m = 0; m < hiddenCount; m++) {
                    let gradient = outputError[k] * hiddenValues[m];
                    outputWeights[k][m] -= gradient * rate;

                }
                outputBias[k] -= outputError[k] * rate;
            }

            for (let i = 0; i < hiddenCount; i++) {
                for (let j = 0; j < inputCount; j++) {
                    let gradient = hiddenError[i] * data.inputs[j];
                    hiddenWeight[i][j] -= gradient * rate;

                }
                hiddenBias[i] -= hiddenError[i] * rate;
            }

            if (
                hiddenWeight.some(row => row.some(Number.isNaN)) ||
                outputWeights.some(row => row.some(Number.isNaN)) ||
                hiddenBias.some(Number.isNaN) ||
                outputBias.some(Number.isNaN)
            ) {
                console.log("NaN detected at epoch:", i);
                return;
            }
            totalLoss += 0.5 * outputError[0] ** 2;
        })
        if (totalLoss < 1e-10) break;
    }
}
backProp();
function test() {
    console.log("=== NEURAL NETWORK TEST ===")
        let prediction = forward({inputs : [4,4]});
        console.log(prediction);
}
test();