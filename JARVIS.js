const data = [];
for (let i = 0; i < 5000; i++) {
    const x = Math.random() * 100;

    const y = 2 * x + 3;

    data.push({
        input: [x],
        target: y
    });
}
let learningRate = 0.0000001;
function randomWeight(fanIn, fanOut) {
    const limit = Math.sqrt(6 / (fanIn + fanOut));

    return (Math.random() * 2 - 1) * limit;
}

function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
}

let nums = [1];
let network = [];
let previousSize = data[0].input.length;

nums.map((layer, i) => {
    let Layer = [];
    for (let i = 0; i < layer; i++) {
        Layer.push({
            weights: Array.from({ length: previousSize }, (_, id) => {
                return randomWeight(previousSize, layer);
            }),

            bias: 1,
            output: 0,
        })
    }
    network.push(Layer);
    previousSize = network[network.length - 1].length;
})

function forward(input) {
    let previous = [input];
    for (const layer of network) {
        let current = [];
        for (const neuron of layer) {
            let total = neuron.bias;
            for (let i = 0; i < previous[previous.length - 1].length; i++) {
                total += previous[previous.length - 1][i] * neuron.weights[i];
            }

            let output = total;
            neuron.output = output;
            current.push(output);
        }

        previous.push(current);
    }
    return previous;
}
let error;

function train() {
    data.map((info, i) => {
        if (error < 0.1) {
            for (let i = 0; i < 100000; i++) {
                let processedData = forward(info.input);
                let prediction = processedData[processedData.length - 1][0];
                error = prediction - info.target;
                for (let i = 0; i < 10; i++) {
                    if (!Number.isFinite(error)) {
                        console.log({ prediction, target: info.target });
                        return;
                    }
                    let outputDelta = error;
                    let deltas = Array.from({ length: network.length }, () => []);
                    deltas[network.length - 1][0] = outputDelta;
                    for (let layerIndex = network.length - 2; layerIndex >= 0; layerIndex--) {
                        const currentLayer = network[layerIndex];
                        const nextLayer = network[layerIndex + 1];

                        for (let neuronIndex = 0; neuronIndex < currentLayer.length; neuronIndex++) {
                            let sum = 0;

                            for (let nextIndex = 0; nextIndex < nextLayer.length; nextIndex++) {
                                sum += nextLayer[nextIndex].weights[neuronIndex] *
                                    deltas[layerIndex + 1][nextIndex];
                            }

                            deltas[layerIndex][neuronIndex] = sum;
                        }
                    }
                    for (let layerIndex = 0; layerIndex < network.length; layerIndex++) {
                        const layerInputs = processedData[layerIndex];

                        for (let neuronIndex = 0; neuronIndex < network[layerIndex].length; neuronIndex++) {
                            const neuron = network[layerIndex][neuronIndex];
                            const delta = deltas[layerIndex][neuronIndex];

                            for (let weightIndex = 0; weightIndex < neuron.weights.length; weightIndex++) {
                                const gradient = delta * layerInputs[weightIndex];
                                neuron.weights[weightIndex] -= learningRate * gradient;
                            }

                            neuron.bias -= learningRate * delta;
                           
                        }
                    }
                }
            }
        }
    })
}
train();
function test() {
    const testInputs = [0, 10, 50, 100];

    for (const x of testInputs) {
        const outputs = forward([x]);
        const prediction = outputs[outputs.length - 1][0];
        const expected = 2 * x + 3;

        console.log({
            input: x,
            prediction: prediction.toFixed(2),
            expected,
            error: (prediction - expected).toFixed(2),
        });
    }
}
test();
