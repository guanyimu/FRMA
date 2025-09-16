classdef Gemm_To_ExpLayer1030 < nnet.layer.Layer & nnet.layer.Formattable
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
        function this = Gemm_To_ExpLayer1030(name, onnxParams)
            this.Name = name;
            this.NumInputs = 2;
            this.NumOutputs = 2;
            this.OutputNames = {'output1', 'output2'};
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
        
        function [output1, output2] = predict(this, input, inputNumDims)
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
            [output1, output2, output1NumDims, output2NumDims] = Gemm_To_ExpFcn(input, inputNumDims, onnxParams, 'Training', false, ...
                'InputDataPermutation', {['as-is'], ['as-is']}, ...
                'OutputDataPermutation', {['as-is'], ['as-is'], ['as-is'], ['as-is']});
            if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output1, output2}))
                fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Gemm_To_ExpLayer1030');
                error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Gemm_To_ExpLayer1030'));
            end
            output1 = dlarray(single(output1), repmat('U', 1, max(2, output1NumDims)));
            output2 = dlarray(single(output2), repmat('U', 1, max(2, output2NumDims)));
            if ~coder.target('MATLAB')
                output1 = extractdata(output1);
                output2 = extractdata(output2);
            end
        end
        
        function [output1, output2] = forward(this, input, inputNumDims)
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
            [output1, output2, output1NumDims, output2NumDims] = Gemm_To_ExpFcn(input, inputNumDims, onnxParams, 'Training', true, ...
                'InputDataPermutation', {['as-is'], ['as-is']}, ...
                'OutputDataPermutation', {['as-is'], ['as-is'], ['as-is'], ['as-is']});
            if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output1, output2}))
                fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Gemm_To_ExpLayer1030');
                error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Gemm_To_ExpLayer1030'));
            end
            output1 = dlarray(single(output1), repmat('U', 1, max(2, output1NumDims)));
            output2 = dlarray(single(output2), repmat('U', 1, max(2, output2NumDims)));
            if ~coder.target('MATLAB')
                output1 = extractdata(output1);
                output2 = extractdata(output2);
            end
        end
    end
end

function [output1, output2, output1NumDims, output2NumDims, state] = Gemm_To_ExpFcn(input, inputNumDims, params, varargin)
%GEMM_TO_EXPFCN Function implementing an imported ONNX network.
%
% THIS FILE WAS AUTO-GENERATED BY importONNXFunction.
% ONNX Operator Set Version: 12
%
% Variable names in this function are taken from the original ONNX file.
%
% [OUTPUT1, OUTPUT2] = Gemm_To_ExpFcn(INPUT, PARAMS)
%			- Evaluates the imported ONNX network GEMM_TO_EXPFCN with input(s)
%			INPUT and the imported network parameters in PARAMS. Returns
%			network output(s) in OUTPUT1, OUTPUT2.
%
% [OUTPUT1, OUTPUT2, STATE] = Gemm_To_ExpFcn(INPUT, PARAMS)
%			- Additionally returns state variables in STATE. When training,
%			use this form and set TRAINING to true.
%
% [__] = Gemm_To_ExpFcn(INPUT, PARAMS, 'NAME1', VAL1, 'NAME2', VAL2, ...)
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
% OUTPUT1, OUTPUT2
%			- Output(s) of the ONNX network.
%			  Without permutation, the size(s) of the outputs are:
%				  OUTPUT1:		[batch_size, 8]				Type: FLOAT
%				  OUTPUT2:		[batch_size, Expoutput2_dim_1]				Type: FLOAT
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
[output1, output2, output1NumDims, output2NumDims, state] = Gemm_To_ExpGraph1018(input, NumDims.input, Vars, NumDims, Training, params.State);
% Postprocess the output data
[output1, output2] = postprocessOutput(output1, output2, outputDataPerms, anyDlarrayInputs, Training, varargin{:});
end

function [output1, output2, output1NumDims1028, output2NumDims1029, state] = Gemm_To_ExpGraph1018(input, inputNumDims1027, Vars, NumDims, Training, state)
% Function implementing the graph 'Gemm_To_ExpGraph1018'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.
Vars.input = input;
NumDims.input = inputNumDims1027;

% Execute the operators:
% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_0_Gemm] = prepareGemmArgs(Vars.input, Vars.model_0_weight, Vars.model_0_bias, Vars.Gemmalpha1019, Vars.Gemmbeta1020, 0, 1, NumDims.model_0_bias);
Vars.x_model_model_0_Gemm = alpha*B*A + beta*C;

% Tanh:
Vars.x_model_model_1_Tanh = tanh(Vars.x_model_model_0_Gemm);
NumDims.x_model_model_1_Tanh = NumDims.x_model_model_0_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_2_Gemm] = prepareGemmArgs(Vars.x_model_model_1_Tanh, Vars.model_2_weight, Vars.model_2_bias, Vars.Gemmalpha1021, Vars.Gemmbeta1022, 0, 1, NumDims.model_2_bias);
Vars.x_model_model_2_Gemm = alpha*B*A + beta*C;

% Tanh:
Vars.x_model_model_3_Tanh = tanh(Vars.x_model_model_2_Gemm);
NumDims.x_model_model_3_Tanh = NumDims.x_model_model_2_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_4_Gemm] = prepareGemmArgs(Vars.x_model_model_3_Tanh, Vars.model_4_weight, Vars.model_4_bias, Vars.Gemmalpha1023, Vars.Gemmbeta1024, 0, 1, NumDims.model_4_bias);
Vars.x_model_model_4_Gemm = alpha*B*A + beta*C;

% Tanh:
Vars.x_model_model_5_Tanh = tanh(Vars.x_model_model_4_Gemm);
NumDims.x_model_model_5_Tanh = NumDims.x_model_model_4_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_mean_layer_Gemm_ou] = prepareGemmArgs(Vars.x_model_model_5_Tanh, Vars.mean_layer_weight, Vars.mean_layer_bias, Vars.Gemmalpha1025, Vars.Gemmbeta1026, 0, 1, NumDims.mean_layer_bias);
Vars.x_mean_layer_Gemm_ou = alpha*B*A + beta*C;

% Tanh:
Vars.x_Tanh_output_0 = tanh(Vars.x_mean_layer_Gemm_ou);
NumDims.x_Tanh_output_0 = NumDims.x_mean_layer_Gemm_ou;

% Add:
Vars.x_Add_output_0 = Vars.x_Tanh_output_0 + Vars.x_Constant_output_0;
NumDims.x_Add_output_0 = max(NumDims.x_Tanh_output_0, NumDims.x_Constant_output_0);

% Div:
Vars.x_Div_output_0 = Vars.x_Add_output_0 ./ Vars.x_Constant_1_output_;
NumDims.x_Div_output_0 = max(NumDims.x_Add_output_0, NumDims.x_Constant_1_output_);

% Mul:
Vars.x_Mul_output_0 = Vars.x_Div_output_0 .* Vars.x_Constant_2_output_;
NumDims.x_Mul_output_0 = max(NumDims.x_Div_output_0, NumDims.x_Constant_2_output_);

% Add:
Vars.x_Add_1_output_0 = Vars.x_Mul_output_0 + Vars.x_Constant_3_output_;
NumDims.x_Add_1_output_0 = max(NumDims.x_Mul_output_0, NumDims.x_Constant_3_output_);

% Shape:
[Vars.x_Shape_output_0, NumDims.x_Shape_output_0] = onnxShape(Vars.x_Add_1_output_0, NumDims.x_Add_1_output_0);

% Expand:
[shape, NumDims.x_Expand_output_0] = prepareExpandArgs(Vars.x_Shape_output_0);
Vars.x_Expand_output_0 = Vars.log_std + zeros(shape);

% Exp:
Vars.output2 = exp(Vars.x_Expand_output_0);
NumDims.output2 = NumDims.x_Expand_output_0;

% Clip:
Vars.output1 = min(Vars.x_Constant_5_output_, max(Vars.x_Constant_4_output_, Vars.x_Add_1_output_0));
NumDims.output1 = NumDims.x_Add_1_output_0;

% Set graph output arguments from Vars and NumDims:
output1 = Vars.output1;
output1NumDims1028 = NumDims.output1;
output2 = Vars.output2;
output2NumDims1029 = NumDims.output2;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [inputDataPerms, outputDataPerms, Training] = parseInputs(input, numDataOutputs, params, varargin)
% Function to validate inputs to Gemm_To_ExpFcn:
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
[inputDataPerms, outputDataPerms, Training] = parseInputs(input, 2, params, varargin{:});
anyDlarrayInputs = any(cellfun(@(x)isa(x, 'dlarray'), {input}));
% Make the input variables into unlabelled dlarrays:
input = makeUnlabeledDlarray(input);
% Permute inputs if requested:
input = permuteInputVar(input, inputDataPerms{1}, 2);
end

function [output1, output2] = postprocessOutput(output1, output2, outputDataPerms, anyDlarrayInputs, Training, varargin)
% Set output type:
if ~anyDlarrayInputs && ~Training
    if isdlarray(output1)
        output1 = extractdata(output1);
    end
    if isdlarray(output2)
        output2 = extractdata(output2);
    end
end
% Permute outputs if requested:
output1 = permuteOutputVar(output1, outputDataPerms{1}, 2);
output2 = permuteOutputVar(output2, outputDataPerms{2}, 2);
end


%% dlarray functions implementing ONNX operators:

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
