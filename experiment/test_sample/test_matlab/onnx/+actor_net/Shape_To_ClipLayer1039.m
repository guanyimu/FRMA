classdef Shape_To_ClipLayer1039 < nnet.layer.Layer & nnet.layer.Formattable
    % A custom layer auto-generated while importing an ONNX network.
    
    %#codegen
    %#ok<*PROPLC>
    %#ok<*NBRAK>
    %#ok<*INUSL>
    %#ok<*VARARG>
    
    properties (Learnable)
        log_std
        mean_layer_bias
        mean_layer_weight
        model_0_bias
        model_0_weight
        model_2_bias
        model_2_weight
        model_4_bias
        model_4_weight
    end
    
    properties
        ONNXParams         % An ONNXParameters object containing parameters used by this layer.
    end
    
    methods
        function this = Shape_To_ClipLayer1039(name, onnxParams)
            this.Name = name;
            this.NumInputs = 2;
            this.OutputNames = {'output'};
            this.ONNXParams = onnxParams;
            this.log_std = onnxParams.Learnables.log_std;
            this.mean_layer_bias = onnxParams.Learnables.mean_layer_bias;
            this.mean_layer_weight = onnxParams.Learnables.mean_layer_weight;
            this.model_0_bias = onnxParams.Learnables.model_0_bias;
            this.model_0_weight = onnxParams.Learnables.model_0_weight;
            this.model_2_bias = onnxParams.Learnables.model_2_bias;
            this.model_2_weight = onnxParams.Learnables.model_2_weight;
            this.model_4_bias = onnxParams.Learnables.model_4_bias;
            this.model_4_weight = onnxParams.Learnables.model_4_weight;
        end
        
        function [output] = predict(this, input, inputNumDims)
            if isdlarray(input)
                input = stripdims(input);
            end
            inputNumDims = numel(inputNumDims);
            onnxParams = this.ONNXParams;
            onnxParams.Learnables.log_std = this.log_std;
            onnxParams.Learnables.mean_layer_bias = this.mean_layer_bias;
            onnxParams.Learnables.mean_layer_weight = this.mean_layer_weight;
            onnxParams.Learnables.model_0_bias = this.model_0_bias;
            onnxParams.Learnables.model_0_weight = this.model_0_weight;
            onnxParams.Learnables.model_2_bias = this.model_2_bias;
            onnxParams.Learnables.model_2_weight = this.model_2_weight;
            onnxParams.Learnables.model_4_bias = this.model_4_bias;
            onnxParams.Learnables.model_4_weight = this.model_4_weight;
            [output, outputNumDims] = Shape_To_ClipFcn(input, inputNumDims, onnxParams, 'Training', false, ...
                'InputDataPermutation', {['as-is'], ['as-is']}, ...
                'OutputDataPermutation', {['as-is'], ['as-is']});
            if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output}))
                fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Shape_To_ClipLayer1039');
                error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Shape_To_ClipLayer1039'));
            end
            output = dlarray(single(output), repmat('U', 1, max(2, outputNumDims)));
            if ~coder.target('MATLAB')
                output = extractdata(output);
            end
        end
        
        function [output] = forward(this, input, inputNumDims)
            if isdlarray(input)
                input = stripdims(input);
            end
            inputNumDims = numel(inputNumDims);
            onnxParams = this.ONNXParams;
            onnxParams.Learnables.log_std = this.log_std;
            onnxParams.Learnables.mean_layer_bias = this.mean_layer_bias;
            onnxParams.Learnables.mean_layer_weight = this.mean_layer_weight;
            onnxParams.Learnables.model_0_bias = this.model_0_bias;
            onnxParams.Learnables.model_0_weight = this.model_0_weight;
            onnxParams.Learnables.model_2_bias = this.model_2_bias;
            onnxParams.Learnables.model_2_weight = this.model_2_weight;
            onnxParams.Learnables.model_4_bias = this.model_4_bias;
            onnxParams.Learnables.model_4_weight = this.model_4_weight;
            [output, outputNumDims] = Shape_To_ClipFcn(input, inputNumDims, onnxParams, 'Training', true, ...
                'InputDataPermutation', {['as-is'], ['as-is']}, ...
                'OutputDataPermutation', {['as-is'], ['as-is']});
            if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output}))
                fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Shape_To_ClipLayer1039');
                error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Shape_To_ClipLayer1039'));
            end
            output = dlarray(single(output), repmat('U', 1, max(2, outputNumDims)));
            if ~coder.target('MATLAB')
                output = extractdata(output);
            end
        end
    end
end

function [output, outputNumDims, state] = Shape_To_ClipFcn(input, inputNumDims, params, varargin)
%SHAPE_TO_CLIPFCN Function implementing an imported ONNX network.
%
% THIS FILE WAS AUTO-GENERATED BY importONNXFunction.
% ONNX Operator Set Version: 12
%
% Variable names in this function are taken from the original ONNX file.
%
% [OUTPUT] = Shape_To_ClipFcn(INPUT, PARAMS)
%			- Evaluates the imported ONNX network SHAPE_TO_CLIPFCN with input(s)
%			INPUT and the imported network parameters in PARAMS. Returns
%			network output(s) in OUTPUT.
%
% [OUTPUT, STATE] = Shape_To_ClipFcn(INPUT, PARAMS)
%			- Additionally returns state variables in STATE. When training,
%			use this form and set TRAINING to true.
%
% [__] = Shape_To_ClipFcn(INPUT, PARAMS, 'NAME1', VAL1, 'NAME2', VAL2, ...)
%			- Specifies additional name-value pairs described below:
%
% 'Training'
% 			Boolean indicating whether the network is being evaluated for
%			prediction or training. If TRAINING is true, state variables
%			will be updated.
%
% 'InputDataPermutation'
%			'auto' - Automatically attempt to determine the permutation
%			 between the dimensions of the input data and the dimensions of
%			the ONNX model input. For example, the permutation from HWCN
%			(MATLAB standard) to NCHW (ONNX standard) uses the vector
%			[4 3 1 2]. See the documentation for IMPORTONNXFUNCTION for
%			more information about automatic permutation.
%
%			'none' - Input(s) are passed in the ONNX model format. See 'Inputs'.
%
%			numeric vector - The permutation vector describing the
%			transformation between input data dimensions and the expected
%			ONNX input dimensions.%
%			cell array - If the network has multiple inputs, each cell
%			contains 'auto', 'none', or a numeric vector.
%
% 'OutputDataPermutation'
%			'auto' - Automatically attempt to determine the permutation
%			between the dimensions of the output and a conventional MATLAB
%			dimension ordering. For example, the permutation from NC (ONNX
%			standard) to CN (MATLAB standard) uses the vector [2 1]. See
%			the documentation for IMPORTONNXFUNCTION for more information
%			about automatic permutation.
%
%			'none' - Return output(s) as given by the ONNX model. See 'Outputs'.
%
%			numeric vector - The permutation vector describing the
%			transformation between the ONNX output dimensions and the
%			desired output dimensions.%
%			cell array - If the network has multiple outputs, each cell
%			contains 'auto', 'none' or a numeric vector.
%
% Inputs:
% -------
% INPUT
%			- Input(s) to the ONNX network.
%			  The input size(s) expected by the ONNX file are:
%				  INPUT:		[batch_size, 5219]				Type: FLOAT
%			  By default, the function will try to permute the input(s)
%			  into this dimension ordering. If the default is incorrect,
%			  use the 'InputDataPermutation' argument to control the
%			  permutation.
%
%
% PARAMS	- Network parameters returned by 'importONNXFunction'.
%
%
% Outputs:
% --------
% OUTPUT
%			- Output(s) of the ONNX network.
%			  Without permutation, the size(s) of the outputs are:
%				  OUTPUT:		[batch_size, Clipoutput_dim_1]				Type: FLOAT
%			  By default, the function will try to permute the output(s)
%			  from this dimension ordering into a conventional MATLAB
%			  ordering. If the default is incorrect, use the
%			  'OutputDataPermutation' argument to control the permutation.
%
% STATE		- (Optional) State variables. When TRAINING is true, these will
% 			  have been updated from the original values in PARAMS.State.
%
%
%  See also importONNXFunction

% Preprocess the input data and arguments:
[input, Training, outputDataPerms, anyDlarrayInputs] = preprocessInput(input, params, varargin{:});
% Put all variables into a single struct to implement dynamic scoping:
[Vars, NumDims] = packageVariables(params, {'input'}, {input}, [inputNumDims]);
% Call the top-level graph function:
[output, outputNumDims, state] = Shape_To_ClipGraph1020(input, NumDims.input, Vars, NumDims, Training, params.State);
% Postprocess the output data
[output] = postprocessOutput(output, outputDataPerms, anyDlarrayInputs, Training, varargin{:});
end

function [output, outputNumDims1038, state] = Shape_To_ClipGraph1020(input, inputNumDims1037, Vars, NumDims, Training, state)
% Function implementing the graph 'Shape_To_ClipGraph1020'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.
Vars.input = input;
NumDims.input = inputNumDims1037;

% Execute the operators:
% Shape:
[Vars.x_Shape_output_0, NumDims.x_Shape_output_0] = onnxShape(Vars.input, NumDims.input);

% Gather:
[Vars.x_Gather_output_0, NumDims.x_Gather_output_0] = onnxGather(Vars.x_Shape_output_0, Vars.x_Constant_output_0, 0, NumDims.x_Shape_output_0, NumDims.x_Constant_output_0);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_output_0] = prepareUnsqueezeArgs(Vars.x_Gather_output_0, Vars.UnsqueezeAxes1021, NumDims.x_Gather_output_0);
Vars.x_Unsqueeze_output_0 = reshape(Vars.x_Gather_output_0, shape);

% Concat:
[Vars.x_Concat_output_0, NumDims.x_Concat_output_0] = onnxConcat(0, {Vars.x_Unsqueeze_output_0, Vars.x_Constant_1_output_}, [NumDims.x_Unsqueeze_output_0, NumDims.x_Constant_1_output_]);

% Reshape:
[shape, NumDims.x_Reshape_output_0] = prepareReshapeArgs(Vars.input, Vars.x_Concat_output_0, NumDims.input, 0);
Vars.x_Reshape_output_0 = reshape(Vars.input, shape{:});

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_0_Gemm] = prepareGemmArgs(Vars.x_Reshape_output_0, Vars.model_0_weight, Vars.model_0_bias, Vars.Gemmalpha1022, Vars.Gemmbeta1023, 0, 1, NumDims.model_0_bias);
Vars.x_model_model_0_Gemm = alpha*B*A + beta*C;

% Relu:
Vars.x_model_model_1_Relu = relu(Vars.x_model_model_0_Gemm);
NumDims.x_model_model_1_Relu = NumDims.x_model_model_0_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_2_Gemm] = prepareGemmArgs(Vars.x_model_model_1_Relu, Vars.model_2_weight, Vars.model_2_bias, Vars.Gemmalpha1024, Vars.Gemmbeta1025, 0, 1, NumDims.model_2_bias);
Vars.x_model_model_2_Gemm = alpha*B*A + beta*C;

% Relu:
Vars.x_model_model_3_Relu = relu(Vars.x_model_model_2_Gemm);
NumDims.x_model_model_3_Relu = NumDims.x_model_model_2_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_4_Gemm] = prepareGemmArgs(Vars.x_model_model_3_Relu, Vars.model_4_weight, Vars.model_4_bias, Vars.Gemmalpha1026, Vars.Gemmbeta1027, 0, 1, NumDims.model_4_bias);
Vars.x_model_model_4_Gemm = alpha*B*A + beta*C;

% Relu:
Vars.x_model_model_5_Relu = relu(Vars.x_model_model_4_Gemm);
NumDims.x_model_model_5_Relu = NumDims.x_model_model_4_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_mean_layer_Gemm_ou] = prepareGemmArgs(Vars.x_model_model_5_Relu, Vars.mean_layer_weight, Vars.mean_layer_bias, Vars.Gemmalpha1028, Vars.Gemmbeta1029, 0, 1, NumDims.mean_layer_bias);
Vars.x_mean_layer_Gemm_ou = alpha*B*A + beta*C;

% Sigmoid:
Vars.x_Sigmoid_output_0 = sigmoid(Vars.x_mean_layer_Gemm_ou);
NumDims.x_Sigmoid_output_0 = NumDims.x_mean_layer_Gemm_ou;

% Mul:
Vars.x_Mul_output_0 = Vars.x_Sigmoid_output_0 .* Vars.x_Constant_2_output_;
NumDims.x_Mul_output_0 = max(NumDims.x_Sigmoid_output_0, NumDims.x_Constant_2_output_);

% Add:
Vars.x_Add_output_0 = Vars.x_Mul_output_0 + Vars.x_Constant_3_output_;
NumDims.x_Add_output_0 = max(NumDims.x_Mul_output_0, NumDims.x_Constant_3_output_);

% Shape:
[Vars.x_Shape_1_output_0, NumDims.x_Shape_1_output_0] = onnxShape(Vars.x_Add_output_0, NumDims.x_Add_output_0);

% Expand:
[shape, NumDims.x_Expand_output_0] = prepareExpandArgs(Vars.x_Shape_1_output_0);
Vars.x_Expand_output_0 = Vars.log_std + zeros(shape);

% Exp:
Vars.x_Exp_output_0 = exp(Vars.x_Expand_output_0);
NumDims.x_Exp_output_0 = NumDims.x_Expand_output_0;

% Shape:
[Vars.x_Shape_2_output_0, NumDims.x_Shape_2_output_0] = onnxShape(Vars.x_Add_output_0, NumDims.x_Add_output_0);

% ConstantOfShape:
[Vars.x_ConstantOfShape_ou, NumDims.x_ConstantOfShape_ou] = onnxConstantOfShape(Vars.ConstantOfShapeValue1030, Vars.x_Shape_2_output_0);

% Add:
Vars.x_Add_1_output_0 = Vars.x_ConstantOfShape_ou + Vars.x_Add_output_0;
NumDims.x_Add_1_output_0 = max(NumDims.x_ConstantOfShape_ou, NumDims.x_Add_output_0);

% Add:
Vars.x_Add_2_output_0 = Vars.x_Add_1_output_0 + Vars.x_Exp_output_0;
NumDims.x_Add_2_output_0 = max(NumDims.x_Add_1_output_0, NumDims.x_Exp_output_0);

% Shape:
[Vars.x_Shape_3_output_0, NumDims.x_Shape_3_output_0] = onnxShape(Vars.x_Add_2_output_0, NumDims.x_Add_2_output_0);

% Expand:
[shape, NumDims.x_Expand_1_output_0] = prepareExpandArgs(Vars.x_Shape_3_output_0);
Vars.x_Expand_1_output_0 = Vars.x_Add_output_0 + zeros(shape);

% Shape:
[Vars.x_Shape_4_output_0, NumDims.x_Shape_4_output_0] = onnxShape(Vars.x_Add_2_output_0, NumDims.x_Add_2_output_0);

% Expand:
[shape, NumDims.x_Expand_2_output_0] = prepareExpandArgs(Vars.x_Shape_4_output_0);
Vars.x_Expand_2_output_0 = Vars.x_Exp_output_0 + zeros(shape);

% Shape:
[Vars.x_Shape_5_output_0, NumDims.x_Shape_5_output_0] = onnxShape(Vars.x_Expand_1_output_0, NumDims.x_Expand_1_output_0);

% Gather:
[Vars.x_Gather_1_output_0, NumDims.x_Gather_1_output_0] = onnxGather(Vars.x_Shape_5_output_0, Vars.x_Constant_4_output_, 0, NumDims.x_Shape_5_output_0, NumDims.x_Constant_4_output_);

% Shape:
[Vars.x_Shape_6_output_0, NumDims.x_Shape_6_output_0] = onnxShape(Vars.x_Expand_1_output_0, NumDims.x_Expand_1_output_0);

% Gather:
[Vars.x_Gather_2_output_0, NumDims.x_Gather_2_output_0] = onnxGather(Vars.x_Shape_6_output_0, Vars.x_Constant_5_output_, 0, NumDims.x_Shape_6_output_0, NumDims.x_Constant_5_output_);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_1_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1031, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_1_output = reshape(Vars.x_Gather_1_output_0, shape);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_2_output] = prepareUnsqueezeArgs(Vars.x_Gather_2_output_0, Vars.UnsqueezeAxes1032, NumDims.x_Gather_2_output_0);
Vars.x_Unsqueeze_2_output = reshape(Vars.x_Gather_2_output_0, shape);

% Concat:
[Vars.x_Concat_1_output_0, NumDims.x_Concat_1_output_0] = onnxConcat(0, {Vars.x_Unsqueeze_1_output, Vars.x_Unsqueeze_2_output}, [NumDims.x_Unsqueeze_1_output, NumDims.x_Unsqueeze_2_output]);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_3_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1033, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_3_output = reshape(Vars.x_Gather_1_output_0, shape);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_4_output] = prepareUnsqueezeArgs(Vars.x_Gather_2_output_0, Vars.UnsqueezeAxes1034, NumDims.x_Gather_2_output_0);
Vars.x_Unsqueeze_4_output = reshape(Vars.x_Gather_2_output_0, shape);

% Concat:
[Vars.x_Concat_2_output_0, NumDims.x_Concat_2_output_0] = onnxConcat(0, {Vars.x_Unsqueeze_3_output, Vars.x_Unsqueeze_4_output}, [NumDims.x_Unsqueeze_3_output, NumDims.x_Unsqueeze_4_output]);

% ConstantOfShape:
[Vars.x_ConstantOfShape_1_, NumDims.x_ConstantOfShape_1_] = onnxConstantOfShape(Vars.ConstantOfShapeValue1035, Vars.x_Concat_1_output_0);

% ConstantOfShape:
[Vars.x_ConstantOfShape_2_, NumDims.x_ConstantOfShape_2_] = onnxConstantOfShape(Vars.ConstantOfShapeValue1036, Vars.x_Concat_2_output_0);

% PLACEHOLDER FUNCTION FOR UNSUPPORTED OPERATOR (RandomNormalLike):
[Vars.x_RandomNormalLike_o, NumDims.x_RandomNormalLike_o] = PLACEHOLDER(Vars.x_ConstantOfShape_1_);

% Mul:
Vars.x_Mul_1_output_0 = Vars.x_ConstantOfShape_2_ .* Vars.x_RandomNormalLike_o;
NumDims.x_Mul_1_output_0 = max(NumDims.x_ConstantOfShape_2_, NumDims.x_RandomNormalLike_o);

% Add:
Vars.x_Add_3_output_0 = Vars.x_Mul_1_output_0 + Vars.x_ConstantOfShape_1_;
NumDims.x_Add_3_output_0 = max(NumDims.x_Mul_1_output_0, NumDims.x_ConstantOfShape_1_);

% Mul:
Vars.x_Mul_2_output_0 = Vars.x_Add_3_output_0 .* Vars.x_Expand_2_output_0;
NumDims.x_Mul_2_output_0 = max(NumDims.x_Add_3_output_0, NumDims.x_Expand_2_output_0);

% Add:
Vars.x_Add_4_output_0 = Vars.x_Expand_1_output_0 + Vars.x_Mul_2_output_0;
NumDims.x_Add_4_output_0 = max(NumDims.x_Expand_1_output_0, NumDims.x_Mul_2_output_0);

% Clip:
Vars.output = min(Vars.x_Constant_7_output_, max(Vars.x_Constant_6_output_, Vars.x_Add_4_output_0));
NumDims.output = NumDims.x_Add_4_output_0;

% Set graph output arguments from Vars and NumDims:
output = Vars.output;
outputNumDims1038 = NumDims.output;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [inputDataPerms, outputDataPerms, Training] = parseInputs(input, numDataOutputs, params, varargin)
% Function to validate inputs to Shape_To_ClipFcn:
p = inputParser;
isValidArrayInput = @(x)isnumeric(x) || isstring(x);
isValidONNXParameters = @(x)isa(x, 'ONNXParameters');
addRequired(p, 'input', isValidArrayInput);
addRequired(p, 'params', isValidONNXParameters);
addParameter(p, 'InputDataPermutation', 'auto');
addParameter(p, 'OutputDataPermutation', 'auto');
addParameter(p, 'Training', false);
parse(p, input, params, varargin{:});
inputDataPerms = p.Results.InputDataPermutation;
outputDataPerms = p.Results.OutputDataPermutation;
Training = p.Results.Training;
if isnumeric(inputDataPerms)
    inputDataPerms = {inputDataPerms};
end
if isstring(inputDataPerms) && isscalar(inputDataPerms) || ischar(inputDataPerms)
    inputDataPerms = repmat({inputDataPerms},1,1);
end
if isnumeric(outputDataPerms)
    outputDataPerms = {outputDataPerms};
end
if isstring(outputDataPerms) && isscalar(outputDataPerms) || ischar(outputDataPerms)
    outputDataPerms = repmat({outputDataPerms},1,numDataOutputs);
end
end

function [input, Training, outputDataPerms, anyDlarrayInputs] = preprocessInput(input, params, varargin)
% Parse input arguments
[inputDataPerms, outputDataPerms, Training] = parseInputs(input, 1, params, varargin{:});
anyDlarrayInputs = any(cellfun(@(x)isa(x, 'dlarray'), {input}));
% Make the input variables into unlabelled dlarrays:
input = makeUnlabeledDlarray(input);
% Permute inputs if requested:
input = permuteInputVar(input, inputDataPerms{1}, 2);
end

function [output] = postprocessOutput(output, outputDataPerms, anyDlarrayInputs, Training, varargin)
% Set output type:
if ~anyDlarrayInputs && ~Training
    if isdlarray(output)
        output = extractdata(output);
    end
end
% Permute outputs if requested:
output = permuteOutputVar(output, outputDataPerms{1}, 2);
end


%% dlarray functions implementing ONNX operators:

function [Y, numDimsY] = onnxConcat(ONNXAxis, XCell, numDimsXArray)
% Concatentation that treats all empties the same. Necessary because
% dlarray.cat does not allow, for example, cat(1, 1x1, 1x0) because the
% second dimension sizes do not match.
numDimsY = numDimsXArray(1);
XCell(cellfun(@isempty, XCell)) = [];
if isempty(XCell)
    Y = dlarray([]);
else
    if ONNXAxis<0
        ONNXAxis = ONNXAxis + numDimsY;
    end
    DLTAxis = numDimsY - ONNXAxis;
    Y = cat(DLTAxis, XCell{:});
end
end

function [Y, numDimsY] = onnxConstantOfShape(value, ONNXShape)
% Returns a DLT tensor with the reverse of the ONNXShape.
DLTShape = fliplr(extractdata(ONNXShape(:)'));
numDimsY = numel(DLTShape);
switch numDimsY
    case 0
        % If shape is empty, output is a scalar
        Y = value;
    case 1
        Y = ones(DLTShape,1) .* value;
    otherwise
        Y = ones(DLTShape) .* value;
end
end

function [Y, numDimsY] = onnxGather(X, ONNXIdx, ONNXAxis, numDimsX, numDimsIdx)
% Function implementing the ONNX Gather operator

% In ONNX, 'Gather' first indexes into dimension ONNXAxis of data, using
% the contents of ONNXIdx as the indices. Then, it reshapes the ONNXAxis
% into the shape of ONNXIdx.
%   Example 1:
% Suppose data has shape [2 3 4 5], ONNXIdx has shape [6 7], and axis=1.
% The result has shape [2 6 7 4 5].
%   Example 2:
% Suppose data has shape [2 3 4 5], ONNXIdx has shape [6], and axis=1.
% The result has shape [2 6 4 5].
%   Example 3:
% Suppose data has shape [2 3 4 5], ONNXIdx has shape [] (a scalar), and axis=1.
% The result has shape [2 4 5].
%
% Since we're using reverse indexing relative to ONNX, in this function
% data and ONNXIdx both have reversed dimension ordering.
numDimsY = numDimsIdx + (numDimsX - 1);
if isempty(X)
    Y = X;
    return;
end
% (1) First, do the subsref part of Gather
if ONNXAxis<0
    ONNXAxis = ONNXAxis + numDimsX;                                 % Axis can be negative. Convert it to its positive equivalent.
end
dltAxis = numDimsX - ONNXAxis;                                      % Convert axis to DLT. ONNXAxis is origin 0 and we index from the end
ONNXIdx(ONNXIdx<0) = ONNXIdx(ONNXIdx<0) + size(X, dltAxis);         % ONNXIdx can have negative components. Make them positive.
dltIdx  = extractdata(ONNXIdx) + 1;                                 % ONNXIdx is origin-0 in ONNX, so add 1 to get dltIdx
% Use subsref to index into data
Indices.subs = repmat({':'}, 1, numDimsX);
Indices.subs{dltAxis} = dltIdx(:);                                  % Index as a column to ensure the output is 1-D in the indexed dimension (for now).
Indices.type = '()';
Y = subsref(X, Indices);
% (2) Now do the reshaping part of Gather
shape = size(Y, 1:numDimsX);
if numDimsIdx == 0
    % Delete the indexed dimension
    shape(dltAxis) = [];
elseif numDimsIdx > 1
    % Reshape the indexed dimension into the shape of ONNXIdx
    shape = [shape(1:dltAxis-1) size(ONNXIdx, 1:numDimsIdx) shape(dltAxis+1:end)];
end
% Extend the shape to 2D so it's valid MATLAB
if numel(shape) < 2
    shape = [shape ones(1,2-numel(shape))];
end
Y = reshape(Y, shape);
end

function [Y, numDimsY] = onnxShape(X, numDimsX)
% Implements the ONNX Shape operator
% Return the reverse ONNX shape as a 1D column vector
switch numDimsX
    case 0
        if isempty(X)
            Y = dlarray(0);
        else
            Y = dlarray(1);
        end
    case 1
        if isempty(X)
            Y = dlarray(0);
        else
            Y = dlarray(size(X,1));
        end
    otherwise
        Y = dlarray(fliplr(size(X, 1:numDimsX))');
end
numDimsY = 1;
end

function [shape, numDimsY] = prepareExpandArgs(ONNXShape)
% Prepares arguments for implementing the ONNX Expand operator

% Broadcast X to ONNXShape. The shape of X must be compatible with ONNXShape.
ONNXShape = extractdata(ONNXShape);
shape = fliplr(ONNXShape(:)');
if numel(shape) < 2
    shape = [shape ones(1, 2-numel(shape))];
end
numDimsY = numel(ONNXShape);
end

function [A, B, C, alpha, beta, numDimsY] = prepareGemmArgs(A, B, C, alpha, beta, transA, transB, numDimsC)
% Prepares arguments for implementing the ONNX Gemm operator
if transA
    A = A';
end
if transB
    B = B';
end
if numDimsC < 2
    C = C(:);   % C can be broadcast to [N M]. Make C a col vector ([N 1])
end
numDimsY = 2;
% Y=B*A because we want (AB)'=B'A', and B and A are already transposed.
end

function [DLTShape, numDimsY] = prepareReshapeArgs(X, ONNXShape, numDimsX, allowzero)
% Prepares arguments for implementing the ONNX Reshape operator
ONNXShape = flip(extractdata(ONNXShape));            % First flip the shape to make it correspond to the dimensions of X.
% In ONNX, 0 means "unchanged" if allowzero is false, and -1 means "infer". In DLT, there is no
% "unchanged", and [] means "infer".
DLTShape = num2cell(ONNXShape);                      % Make a cell array so we can include [].
% Replace zeros with the actual size if allowzero is true
if any(ONNXShape==0) && allowzero==0
    i0 = find(ONNXShape==0);
    DLTShape(i0) = num2cell(size(X, numDimsX - numel(ONNXShape) + i0));  % right-align the shape vector and dims
end
if any(ONNXShape == -1)
    % Replace -1 with []
    i = ONNXShape == -1;
    DLTShape{i} = [];
end
if numel(DLTShape)==1
    DLTShape = [DLTShape 1];
end
numDimsY = numel(ONNXShape);
end

function [newShape, numDimsY] = prepareUnsqueezeArgs(X, ONNXAxes, numDimsX)
% Prepares arguments for implementing the ONNX Unsqueeze operator
numDimsY = numDimsX + numel(ONNXAxes);
ONNXAxes = extractdata(ONNXAxes);
ONNXAxes(ONNXAxes<0) = ONNXAxes(ONNXAxes<0) + numDimsY;
ONNXAxes = sort(ONNXAxes);                                              % increasing order
if numDimsY == 1
    newShape = size(X);
else
    DLTAxes  = flip(numDimsY - ONNXAxes);                                  % increasing order
    newShape = ones(1, numDimsY);
    posToSet = setdiff(1:numDimsY, DLTAxes, 'stable');
    newShape(posToSet) = size(X, 1:numel(posToSet));
end
end

%% Utility functions:

function s = appendStructs(varargin)
% s = appendStructs(s1, s2,...). Assign all fields in s1, s2,... into s.
if isempty(varargin)
    s = struct;
else
    s = varargin{1};
    for i = 2:numel(varargin)
        fromstr = varargin{i};
        fs = fieldnames(fromstr);
        for j = 1:numel(fs)
            s.(fs{j}) = fromstr.(fs{j});
        end
    end
end
end

function checkInputSize(inputShape, expectedShape, inputName)

if numel(expectedShape)==0
    % The input is a scalar
    if ~isequal(inputShape, [1 1])
        inputSizeStr = makeSizeString(inputShape);
        error(message('nnet_cnn_onnx:onnx:InputNeedsResize',inputName, "[1,1]", inputSizeStr));
    end
elseif numel(expectedShape)==1
    % The input is a vector
    if ~shapeIsColumnVector(inputShape) || ~iSizesMatch({inputShape(1)}, expectedShape)
        expectedShape{2} = 1;
        expectedSizeStr = makeSizeString(expectedShape);
        inputSizeStr = makeSizeString(inputShape);
        error(message('nnet_cnn_onnx:onnx:InputNeedsResize',inputName, expectedSizeStr, inputSizeStr));
    end
else
    % The input has 2 dimensions or more
    
    % The input dimensions have been reversed; flip them back to compare to the
    % expected ONNX shape.
    inputShape = fliplr(inputShape);
    
    % If the expected shape has fewer dims than the input shape, error.
    if numel(expectedShape) < numel(inputShape)
        expectedSizeStr = strjoin(["[", strjoin(string(expectedShape), ","), "]"], "");
        error(message('nnet_cnn_onnx:onnx:InputHasGreaterNDims', inputName, expectedSizeStr));
    end
    
    % Prepad the input shape with trailing ones up to the number of elements in
    % expectedShape
    inputShape = num2cell([ones(1, numel(expectedShape) - length(inputShape)) inputShape]);
    
    % Find the number of variable size dimensions in the expected shape
    numVariableInputs = sum(cellfun(@(x) isa(x, 'char') || isa(x, 'string'), expectedShape));
    
    % Find the number of input dimensions that are not in the expected shape
    % and cannot be represented by a variable dimension
    nonMatchingInputDims = setdiff(string(inputShape), string(expectedShape));
    numNonMatchingInputDims  = numel(nonMatchingInputDims) - numVariableInputs;
    
    expectedSizeStr = makeSizeString(expectedShape);
    inputSizeStr = makeSizeString(inputShape);
    if numNonMatchingInputDims == 0 && ~iSizesMatch(inputShape, expectedShape)
        % The actual and expected input dimensions match, but in
        % a different order. The input needs to be permuted.
        error(message('nnet_cnn_onnx:onnx:InputNeedsPermute',inputName, expectedSizeStr, inputSizeStr));
    elseif numNonMatchingInputDims > 0
        % The actual and expected input sizes do not match.
        error(message('nnet_cnn_onnx:onnx:InputNeedsResize',inputName, expectedSizeStr, inputSizeStr));
    end
end
end

function doesMatch = iSizesMatch(inputShape, expectedShape)
% Check whether the input and expected shapes match, in order.
% Size elements match if (1) the elements are equal, or (2) the expected
% size element is a variable (represented by a character vector or string)
doesMatch = true;
for i=1:numel(inputShape)
    if ~(isequal(inputShape{i},expectedShape{i}) || ischar(expectedShape{i}) || isstring(expectedShape{i}))
        doesMatch = false;
        return
    end
end
end

function sizeStr = makeSizeString(shape)
sizeStr = strjoin(["[", strjoin(string(shape), ","), "]"], "");
end

function isVec = shapeIsColumnVector(shape)
if numel(shape) == 2 && shape(2) == 1
    isVec = true;
else
    isVec = false;
end
end
function X = makeUnlabeledDlarray(X)
% Make numeric X into an unlabelled dlarray
if isa(X, 'dlarray')
    X = stripdims(X);
elseif isnumeric(X)
    if isinteger(X)
        % Make ints double so they can combine with anything without
        % reducing precision
        X = double(X);
    end
    X = dlarray(X);
end
end

function [Vars, NumDims] = packageVariables(params, inputNames, inputValues, inputNumDims)
% inputNames, inputValues are cell arrays. inputRanks is a numeric vector.
Vars = appendStructs(params.Learnables, params.Nonlearnables, params.State);
NumDims = params.NumDimensions;
% Add graph inputs
for i = 1:numel(inputNames)
    Vars.(inputNames{i}) = inputValues{i};
    NumDims.(inputNames{i}) = inputNumDims(i);
end
end

function X = permuteInputVar(X, userDataPerm, onnxNDims)
% Returns reverse-ONNX ordering
if onnxNDims == 0
    return;
elseif onnxNDims == 1 && isvector(X)
    X = X(:);
    return;
elseif isnumeric(userDataPerm)
    % Permute into reverse ONNX ordering
    if numel(userDataPerm) ~= onnxNDims
        error(message('nnet_cnn_onnx:onnx:InputPermutationSize', numel(userDataPerm), onnxNDims));
    end
    perm = fliplr(userDataPerm);
elseif isequal(userDataPerm, 'auto') && onnxNDims == 4
    % Permute MATLAB HWCN to reverse onnx (WHCN)
    perm = [2 1 3 4];
elseif isequal(userDataPerm, 'as-is')
    % Do not permute the input
    perm = 1:ndims(X);
else
    % userDataPerm is either 'none' or 'auto' with no default, which means
    % it's already in onnx ordering, so just make it reverse onnx
    perm = max(2,onnxNDims):-1:1;
end
X = permute(X, perm);
end

function Y = permuteOutputVar(Y, userDataPerm, onnxNDims)
switch onnxNDims
    case 0
        perm = [];
    case 1
        if isnumeric(userDataPerm)
            % Use the user's permutation because Y is a column vector which
            % already matches ONNX.
            perm = userDataPerm;
        elseif isequal(userDataPerm, 'auto')
            % Treat the 1D onnx vector as a 2D column and transpose it
            perm = [2 1];
        else
            % userDataPerm is 'none'. Leave Y alone because it already
            % matches onnx.
            perm = [];
        end
    otherwise
        % ndims >= 2
        if isnumeric(userDataPerm)
            % Use the inverse of the user's permutation. This is not just the
            % flip of the permutation vector.
            perm = onnxNDims + 1 - userDataPerm;
        elseif isequal(userDataPerm, 'auto')
            if onnxNDims == 2
                % Permute reverse ONNX CN to DLT CN (do nothing)
                perm = [];
            elseif onnxNDims == 4
                % Permute reverse onnx (WHCN) to MATLAB HWCN
                perm = [2 1 3 4];
            else
                % User wants the output in ONNX ordering, so just reverse it from
                % reverse onnx
                perm = onnxNDims:-1:1;
            end
        elseif isequal(userDataPerm, 'as-is')
            % Do not permute the input
            perm = 1:ndims(Y);
        else
            % userDataPerm is 'none', so just make it reverse onnx
            perm = onnxNDims:-1:1;
        end
end
if ~isempty(perm)
    Y = permute(Y, perm);
end
end

function s = updateStruct(s, t)
% Set all existing fields in s from fields in t, ignoring extra fields in t.
for name = transpose(fieldnames(s))
    s.(name{1}) = t.(name{1});
end
end
