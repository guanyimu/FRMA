classdef Split_To_ConcatLayer1250 < nnet.layer.Layer & nnet.layer.Formattable
% A custom layer auto-generated while importing an ONNX network.

%#codegen
%#ok<*PROPLC>
%#ok<*NBRAK>
%#ok<*INUSL>
%#ok<*VARARG>

properties (Learnable)
alg_o_actor_log_std
alg_o_actor_mean_l_1
alg_o_actor_mean_lay
alg_o_actor_model_0_
alg_o_actor_model_2_
alg_o_actor_model__1
alg_o_actor_model__2
alg_o_encoder_a_m_10
alg_o_encoder_a_m_3
alg_o_encoder_a_m_4
alg_o_encoder_a_m_5
alg_o_encoder_a_m_6
alg_o_encoder_a_m_7
alg_o_encoder_a_m_8
alg_o_encoder_a_m_9
alg_o_encoder_a_ob_1
alg_o_encoder_a_ob_2
onnx__Expand_740
onnx__MatMul_941
onnx__MatMul_944
onnx__MatMul_957
onnx__MatMul_962
x_Constant_21_output
x_Constant_32_output
x_Constant_33_output
x_encoder_a_Const_14
x_encoder_a_Const_15
x_encoder_a_mode_17
x_encoder_a_mode_19
x_encoder_a_mode_22
x_encoder_a_mode_23
x_encoder_a_mode_36
x_encoder_a_mode_43
x_encoder_a_mode_58
x_encoder_a_mode_65
x_encoder_a_mode_72
x_encoder_a_mode_73
end

properties
ONNXParams         % An ONNXParameters object containing parameters used by this layer.
end

methods
function this = Split_To_ConcatLayer1250(name, onnxParams)
this.Name = name;
this.NumInputs = 2;
this.OutputNames = {'output1'};
this.ONNXParams = onnxParams;
this.alg_o_actor_log_std = onnxParams.Learnables.alg_o_actor_log_std;
this.alg_o_actor_mean_l_1 = onnxParams.Learnables.alg_o_actor_mean_l_1;
this.alg_o_actor_mean_lay = onnxParams.Learnables.alg_o_actor_mean_lay;
this.alg_o_actor_model_0_ = onnxParams.Learnables.alg_o_actor_model_0_;
this.alg_o_actor_model_2_ = onnxParams.Learnables.alg_o_actor_model_2_;
this.alg_o_actor_model__1 = onnxParams.Learnables.alg_o_actor_model__1;
this.alg_o_actor_model__2 = onnxParams.Learnables.alg_o_actor_model__2;
this.alg_o_encoder_a_m_10 = onnxParams.Learnables.alg_o_encoder_a_m_10;
this.alg_o_encoder_a_m_3 = onnxParams.Learnables.alg_o_encoder_a_m_3;
this.alg_o_encoder_a_m_4 = onnxParams.Learnables.alg_o_encoder_a_m_4;
this.alg_o_encoder_a_m_5 = onnxParams.Learnables.alg_o_encoder_a_m_5;
this.alg_o_encoder_a_m_6 = onnxParams.Learnables.alg_o_encoder_a_m_6;
this.alg_o_encoder_a_m_7 = onnxParams.Learnables.alg_o_encoder_a_m_7;
this.alg_o_encoder_a_m_8 = onnxParams.Learnables.alg_o_encoder_a_m_8;
this.alg_o_encoder_a_m_9 = onnxParams.Learnables.alg_o_encoder_a_m_9;
this.alg_o_encoder_a_ob_1 = onnxParams.Learnables.alg_o_encoder_a_ob_1;
this.alg_o_encoder_a_ob_2 = onnxParams.Learnables.alg_o_encoder_a_ob_2;
this.onnx__Expand_740 = onnxParams.Learnables.onnx__Expand_740;
this.onnx__MatMul_941 = onnxParams.Learnables.onnx__MatMul_941;
this.onnx__MatMul_944 = onnxParams.Learnables.onnx__MatMul_944;
this.onnx__MatMul_957 = onnxParams.Learnables.onnx__MatMul_957;
this.onnx__MatMul_962 = onnxParams.Learnables.onnx__MatMul_962;
this.x_Constant_21_output = onnxParams.Learnables.x_Constant_21_output;
this.x_Constant_32_output = onnxParams.Learnables.x_Constant_32_output;
this.x_Constant_33_output = onnxParams.Learnables.x_Constant_33_output;
this.x_encoder_a_Const_14 = onnxParams.Learnables.x_encoder_a_Const_14;
this.x_encoder_a_Const_15 = onnxParams.Learnables.x_encoder_a_Const_15;
this.x_encoder_a_mode_17 = onnxParams.Learnables.x_encoder_a_mode_17;
this.x_encoder_a_mode_19 = onnxParams.Learnables.x_encoder_a_mode_19;
this.x_encoder_a_mode_22 = onnxParams.Learnables.x_encoder_a_mode_22;
this.x_encoder_a_mode_23 = onnxParams.Learnables.x_encoder_a_mode_23;
this.x_encoder_a_mode_36 = onnxParams.Learnables.x_encoder_a_mode_36;
this.x_encoder_a_mode_43 = onnxParams.Learnables.x_encoder_a_mode_43;
this.x_encoder_a_mode_58 = onnxParams.Learnables.x_encoder_a_mode_58;
this.x_encoder_a_mode_65 = onnxParams.Learnables.x_encoder_a_mode_65;
this.x_encoder_a_mode_72 = onnxParams.Learnables.x_encoder_a_mode_72;
this.x_encoder_a_mode_73 = onnxParams.Learnables.x_encoder_a_mode_73;
end

function [output1] = predict(this, input, inputNumDims)
if isdlarray(input)
input = stripdims(input);
end
inputNumDims = numel(inputNumDims);
onnxParams = this.ONNXParams;
onnxParams.Learnables.alg_o_actor_log_std = this.alg_o_actor_log_std;
onnxParams.Learnables.alg_o_actor_mean_l_1 = this.alg_o_actor_mean_l_1;
onnxParams.Learnables.alg_o_actor_mean_lay = this.alg_o_actor_mean_lay;
onnxParams.Learnables.alg_o_actor_model_0_ = this.alg_o_actor_model_0_;
onnxParams.Learnables.alg_o_actor_model_2_ = this.alg_o_actor_model_2_;
onnxParams.Learnables.alg_o_actor_model__1 = this.alg_o_actor_model__1;
onnxParams.Learnables.alg_o_actor_model__2 = this.alg_o_actor_model__2;
onnxParams.Learnables.alg_o_encoder_a_m_10 = this.alg_o_encoder_a_m_10;
onnxParams.Learnables.alg_o_encoder_a_m_3 = this.alg_o_encoder_a_m_3;
onnxParams.Learnables.alg_o_encoder_a_m_4 = this.alg_o_encoder_a_m_4;
onnxParams.Learnables.alg_o_encoder_a_m_5 = this.alg_o_encoder_a_m_5;
onnxParams.Learnables.alg_o_encoder_a_m_6 = this.alg_o_encoder_a_m_6;
onnxParams.Learnables.alg_o_encoder_a_m_7 = this.alg_o_encoder_a_m_7;
onnxParams.Learnables.alg_o_encoder_a_m_8 = this.alg_o_encoder_a_m_8;
onnxParams.Learnables.alg_o_encoder_a_m_9 = this.alg_o_encoder_a_m_9;
onnxParams.Learnables.alg_o_encoder_a_ob_1 = this.alg_o_encoder_a_ob_1;
onnxParams.Learnables.alg_o_encoder_a_ob_2 = this.alg_o_encoder_a_ob_2;
onnxParams.Learnables.onnx__Expand_740 = this.onnx__Expand_740;
onnxParams.Learnables.onnx__MatMul_941 = this.onnx__MatMul_941;
onnxParams.Learnables.onnx__MatMul_944 = this.onnx__MatMul_944;
onnxParams.Learnables.onnx__MatMul_957 = this.onnx__MatMul_957;
onnxParams.Learnables.onnx__MatMul_962 = this.onnx__MatMul_962;
onnxParams.Learnables.x_Constant_21_output = this.x_Constant_21_output;
onnxParams.Learnables.x_Constant_32_output = this.x_Constant_32_output;
onnxParams.Learnables.x_Constant_33_output = this.x_Constant_33_output;
onnxParams.Learnables.x_encoder_a_Const_14 = this.x_encoder_a_Const_14;
onnxParams.Learnables.x_encoder_a_Const_15 = this.x_encoder_a_Const_15;
onnxParams.Learnables.x_encoder_a_mode_17 = this.x_encoder_a_mode_17;
onnxParams.Learnables.x_encoder_a_mode_19 = this.x_encoder_a_mode_19;
onnxParams.Learnables.x_encoder_a_mode_22 = this.x_encoder_a_mode_22;
onnxParams.Learnables.x_encoder_a_mode_23 = this.x_encoder_a_mode_23;
onnxParams.Learnables.x_encoder_a_mode_36 = this.x_encoder_a_mode_36;
onnxParams.Learnables.x_encoder_a_mode_43 = this.x_encoder_a_mode_43;
onnxParams.Learnables.x_encoder_a_mode_58 = this.x_encoder_a_mode_58;
onnxParams.Learnables.x_encoder_a_mode_65 = this.x_encoder_a_mode_65;
onnxParams.Learnables.x_encoder_a_mode_72 = this.x_encoder_a_mode_72;
onnxParams.Learnables.x_encoder_a_mode_73 = this.x_encoder_a_mode_73;
[output1, output1NumDims] = Split_To_ConcatFcn(input, inputNumDims, onnxParams, 'Training', false, ...
'InputDataPermutation', {['as-is'], ['as-is']}, ...
'OutputDataPermutation', {['as-is'], ['as-is']});
if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output1}))
fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Split_To_ConcatLayer1250');
error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Split_To_ConcatLayer1250'));
end
output1 = dlarray(single(output1), repmat('U', 1, max(2, output1NumDims)));
if ~coder.target('MATLAB')
output1 = extractdata(output1);
end
end

function [output1] = forward(this, input, inputNumDims)
if isdlarray(input)
input = stripdims(input);
end
inputNumDims = numel(inputNumDims);
onnxParams = this.ONNXParams;
onnxParams.Learnables.alg_o_actor_log_std = this.alg_o_actor_log_std;
onnxParams.Learnables.alg_o_actor_mean_l_1 = this.alg_o_actor_mean_l_1;
onnxParams.Learnables.alg_o_actor_mean_lay = this.alg_o_actor_mean_lay;
onnxParams.Learnables.alg_o_actor_model_0_ = this.alg_o_actor_model_0_;
onnxParams.Learnables.alg_o_actor_model_2_ = this.alg_o_actor_model_2_;
onnxParams.Learnables.alg_o_actor_model__1 = this.alg_o_actor_model__1;
onnxParams.Learnables.alg_o_actor_model__2 = this.alg_o_actor_model__2;
onnxParams.Learnables.alg_o_encoder_a_m_10 = this.alg_o_encoder_a_m_10;
onnxParams.Learnables.alg_o_encoder_a_m_3 = this.alg_o_encoder_a_m_3;
onnxParams.Learnables.alg_o_encoder_a_m_4 = this.alg_o_encoder_a_m_4;
onnxParams.Learnables.alg_o_encoder_a_m_5 = this.alg_o_encoder_a_m_5;
onnxParams.Learnables.alg_o_encoder_a_m_6 = this.alg_o_encoder_a_m_6;
onnxParams.Learnables.alg_o_encoder_a_m_7 = this.alg_o_encoder_a_m_7;
onnxParams.Learnables.alg_o_encoder_a_m_8 = this.alg_o_encoder_a_m_8;
onnxParams.Learnables.alg_o_encoder_a_m_9 = this.alg_o_encoder_a_m_9;
onnxParams.Learnables.alg_o_encoder_a_ob_1 = this.alg_o_encoder_a_ob_1;
onnxParams.Learnables.alg_o_encoder_a_ob_2 = this.alg_o_encoder_a_ob_2;
onnxParams.Learnables.onnx__Expand_740 = this.onnx__Expand_740;
onnxParams.Learnables.onnx__MatMul_941 = this.onnx__MatMul_941;
onnxParams.Learnables.onnx__MatMul_944 = this.onnx__MatMul_944;
onnxParams.Learnables.onnx__MatMul_957 = this.onnx__MatMul_957;
onnxParams.Learnables.onnx__MatMul_962 = this.onnx__MatMul_962;
onnxParams.Learnables.x_Constant_21_output = this.x_Constant_21_output;
onnxParams.Learnables.x_Constant_32_output = this.x_Constant_32_output;
onnxParams.Learnables.x_Constant_33_output = this.x_Constant_33_output;
onnxParams.Learnables.x_encoder_a_Const_14 = this.x_encoder_a_Const_14;
onnxParams.Learnables.x_encoder_a_Const_15 = this.x_encoder_a_Const_15;
onnxParams.Learnables.x_encoder_a_mode_17 = this.x_encoder_a_mode_17;
onnxParams.Learnables.x_encoder_a_mode_19 = this.x_encoder_a_mode_19;
onnxParams.Learnables.x_encoder_a_mode_22 = this.x_encoder_a_mode_22;
onnxParams.Learnables.x_encoder_a_mode_23 = this.x_encoder_a_mode_23;
onnxParams.Learnables.x_encoder_a_mode_36 = this.x_encoder_a_mode_36;
onnxParams.Learnables.x_encoder_a_mode_43 = this.x_encoder_a_mode_43;
onnxParams.Learnables.x_encoder_a_mode_58 = this.x_encoder_a_mode_58;
onnxParams.Learnables.x_encoder_a_mode_65 = this.x_encoder_a_mode_65;
onnxParams.Learnables.x_encoder_a_mode_72 = this.x_encoder_a_mode_72;
onnxParams.Learnables.x_encoder_a_mode_73 = this.x_encoder_a_mode_73;
[output1, output1NumDims] = Split_To_ConcatFcn(input, inputNumDims, onnxParams, 'Training', true, ...
'InputDataPermutation', {['as-is'], ['as-is']}, ...
'OutputDataPermutation', {['as-is'], ['as-is']});
if any(cellfun(@(A)~isnumeric(A) && ~islogical(A), {output1}))
fprintf('Runtime error in network. At least one output of custom layer ''%s'' is a non-numeric, non-logical value.\n', 'Split_To_ConcatLayer1250');
error(message('nnet_cnn_onnx:onnx:BadCustomLayerRuntimeOutput', 'Split_To_ConcatLayer1250'));
end
output1 = dlarray(single(output1), repmat('U', 1, max(2, output1NumDims)));
if ~coder.target('MATLAB')
output1 = extractdata(output1);
end
end
end
end

function [output1, output1NumDims, state] = Split_To_ConcatFcn(input, inputNumDims, params, varargin)
%SPLIT_TO_CONCATFCN Function implementing an imported ONNX network. 
% 
% THIS FILE WAS AUTO-GENERATED BY importONNXFunction.
% ONNX Operator Set Version: 12
% 
% Variable names in this function are taken from the original ONNX file.
% 
% [OUTPUT1] = Split_To_ConcatFcn(INPUT, PARAMS)
%			- Evaluates the imported ONNX network SPLIT_TO_CONCATFCN with input(s)
%			INPUT and the imported network parameters in PARAMS. Returns
%			network output(s) in OUTPUT1.
% 
% [OUTPUT1, STATE] = Split_To_ConcatFcn(INPUT, PARAMS)
%			- Additionally returns state variables in STATE. When training,
%			use this form and set TRAINING to true.
% 
% [__] = Split_To_ConcatFcn(INPUT, PARAMS, 'NAME1', VAL1, 'NAME2', VAL2, ...)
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
%				  INPUT:		[batch_size, 10263]				Type: FLOAT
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
% OUTPUT1
%			- Output(s) of the ONNX network.
%			  Without permutation, the size(s) of the outputs are:
%				  OUTPUT1:		[batch_size, 1]				Type: FLOAT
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
[output1, output1NumDims, state] = Split_To_ConcatGraph1189(input, NumDims.input, Vars, NumDims, Training, params.State);
% Postprocess the output data
[output1] = postprocessOutput(output1, outputDataPerms, anyDlarrayInputs, Training, varargin{:});
end

function [output1, output1NumDims1249, state] = Split_To_ConcatGraph1189(input, inputNumDims1248, Vars, NumDims, Training, state)
% Function implementing the graph 'Split_To_ConcatGraph1189'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.
Vars.input = input;
NumDims.input = inputNumDims1248;

% Execute the operators:
% Split:
[Vars.x_Split_output_0, Vars.x_Split_output_1, Vars.x_Split_output_2, Vars.x_Split_output_3, Vars.x_Split_output_4, Vars.x_Split_output_5, NumDims.x_Split_output_0, NumDims.x_Split_output_1, NumDims.x_Split_output_2, NumDims.x_Split_output_3, NumDims.x_Split_output_4, NumDims.x_Split_output_5] = onnxSplit(Vars.input, 1, Vars.SplitSplit1190, 0, NumDims.input);

% Shape:
[Vars.x_encoder_a_Shape_ou, NumDims.x_encoder_a_Shape_ou] = onnxShape(Vars.x_Split_output_2, NumDims.x_Split_output_2);

% Gather:
[Vars.x_encoder_a_Gather_o, NumDims.x_encoder_a_Gather_o] = onnxGather(Vars.x_encoder_a_Shape_ou, Vars.x_encoder_a_Const_13, 0, NumDims.x_encoder_a_Shape_ou, NumDims.x_encoder_a_Const_13);

% Slice:
[Indices, NumDims.x_encoder_a_Slice_ou] = prepareSliceArgs(Vars.x_Split_output_2, Vars.x_encoder_a_Const_27, Vars.x_encoder_a_Const_28, Vars.x_encoder_a_Const_24, Vars.x_encoder_a_Const_29, NumDims.x_Split_output_2);
Vars.x_encoder_a_Slice_ou = subsref(Vars.x_Split_output_2, Indices);

% Slice:
[Indices, NumDims.x_encoder_a_Slice_1_] = prepareSliceArgs(Vars.x_Split_output_2, Vars.x_encoder_a_Const_31, Vars.x_encoder_a_Const_32, Vars.x_encoder_a_Const_30, Vars.x_encoder_a_Const_33, NumDims.x_Split_output_2);
Vars.x_encoder_a_Slice_1_ = subsref(Vars.x_Split_output_2, Indices);

% Unsqueeze:
[shape, NumDims.x_encoder_a_Unsque_3] = prepareUnsqueezeArgs(Vars.x_encoder_a_Gather_o, Vars.UnsqueezeAxes1191, NumDims.x_encoder_a_Gather_o);
Vars.x_encoder_a_Unsque_3 = reshape(Vars.x_encoder_a_Gather_o, shape);

% Concat:
[Vars.x_encoder_a_Concat_o, NumDims.x_encoder_a_Concat_o] = onnxConcat(0, {Vars.x_encoder_a_Unsque_3, Vars.x_encoder_a_Const_3, Vars.x_encoder_a_Const_4}, [NumDims.x_encoder_a_Unsque_3, NumDims.x_encoder_a_Const_3, NumDims.x_encoder_a_Const_4]);

% Reshape:
[shape, NumDims.x_encoder_a_Reshap_4] = prepareReshapeArgs(Vars.x_encoder_a_Slice_1_, Vars.x_encoder_a_Concat_o, NumDims.x_encoder_a_Slice_1_, 0);
Vars.x_encoder_a_Reshap_4 = reshape(Vars.x_encoder_a_Slice_1_, shape{:});

% Split:
[Vars.x_encoder_a_Split_ou, Vars.x_encoder_a_Split__1, NumDims.x_encoder_a_Split_ou, NumDims.x_encoder_a_Split__1] = onnxSplit(Vars.x_encoder_a_Reshap_4, 2, Vars.SplitSplit1192, 0, NumDims.x_encoder_a_Reshap_4);

% Unsqueeze:
[shape, NumDims.x_encoder_a_Unsqueez] = prepareUnsqueezeArgs(Vars.x_encoder_a_Gather_o, Vars.UnsqueezeAxes1193, NumDims.x_encoder_a_Gather_o);
Vars.x_encoder_a_Unsqueez = reshape(Vars.x_encoder_a_Gather_o, shape);

% Concat:
[Vars.x_encoder_a_Concat_1, NumDims.x_encoder_a_Concat_1] = onnxConcat(0, {Vars.x_encoder_a_Unsqueez, Vars.x_encoder_a_Const_6, Vars.x_encoder_a_Const_7}, [NumDims.x_encoder_a_Unsqueez, NumDims.x_encoder_a_Const_6, NumDims.x_encoder_a_Const_7]);

% ConstantOfShape:
[Vars.x_encoder_a_Const_2, NumDims.x_encoder_a_Const_2] = onnxConstantOfShape(Vars.ConstantOfShapeValue1194, Vars.x_encoder_a_Concat_1);

% Cast:
Vars.x_encoder_a_Cast_out = single(Vars.x_encoder_a_Const_2);
NumDims.x_encoder_a_Cast_out = NumDims.x_encoder_a_Const_2;

% Mul:
Vars.x_encoder_a_Mul_outp = Vars.x_encoder_a_Cast_out .* Vars.x_encoder_a_Const_8;
NumDims.x_encoder_a_Mul_outp = max(NumDims.x_encoder_a_Cast_out, NumDims.x_encoder_a_Const_8);

% ReduceSum:
dims = prepareReduceArgs(Vars.ReduceSumAxes1195, NumDims.x_Split_output_3);
Vars.x_encoder_a_ReduceSu = sum(Vars.x_Split_output_3, dims);
[Vars.x_encoder_a_ReduceSu, NumDims.x_encoder_a_ReduceSu] = onnxSqueeze(Vars.x_encoder_a_ReduceSu, Vars.ReduceSumAxes1195, NumDims.x_Split_output_3);

% Cast:
Vars.x_encoder_a_Cast_1_o = cast(int32(extractdata(Vars.x_encoder_a_ReduceSu)), 'like', Vars.x_encoder_a_ReduceSu);
NumDims.x_encoder_a_Cast_1_o = NumDims.x_encoder_a_ReduceSu;

% Reshape:
[shape, NumDims.x_encoder_a_Reshape_] = prepareReshapeArgs(Vars.x_encoder_a_Cast_1_o, Vars.x_encoder_a_Const_9, NumDims.x_encoder_a_Cast_1_o, 0);
Vars.x_encoder_a_Reshape_ = reshape(Vars.x_encoder_a_Cast_1_o, shape{:});

% Sub:
Vars.x_encoder_a_Sub_outp = Vars.x_encoder_a_Reshape_ - Vars.x_encoder_a_Const_10;
NumDims.x_encoder_a_Sub_outp = max(NumDims.x_encoder_a_Reshape_, NumDims.x_encoder_a_Const_10);

% Gather:
[Vars.x_encoder_a_Gather_1, NumDims.x_encoder_a_Gather_1] = onnxGather(Vars.x_encoder_a_Split_ou, Vars.x_encoder_a_Sub_outp, 1, NumDims.x_encoder_a_Split_ou, NumDims.x_encoder_a_Sub_outp);

% Div:
Vars.x_encoder_a_obs_n_24 = Vars.x_encoder_a_Gather_1 ./ Vars.onnx__Div_938;
NumDims.x_encoder_a_obs_n_24 = max(NumDims.x_encoder_a_Gather_1, NumDims.onnx__Div_938);

% Abs:
Vars.x_encoder_a_obs_nn_o = abs(Vars.x_encoder_a_obs_n_24);
NumDims.x_encoder_a_obs_nn_o = NumDims.x_encoder_a_obs_n_24;

% Add:
Vars.x_encoder_a_obs_n_22 = Vars.x_encoder_a_obs_nn_o + Vars.x_encoder_a_obs_n_23;
NumDims.x_encoder_a_obs_n_22 = max(NumDims.x_encoder_a_obs_nn_o, NumDims.x_encoder_a_obs_n_23);

% Log:
Vars.x_encoder_a_obs_n_25 = log(Vars.x_encoder_a_obs_n_22);
NumDims.x_encoder_a_obs_n_25 = NumDims.x_encoder_a_obs_n_22;

% Sign:
Vars.x_encoder_a_obs_n_27 = sign(Vars.x_encoder_a_obs_n_24);
NumDims.x_encoder_a_obs_n_27 = NumDims.x_encoder_a_obs_n_24;

% Mul:
Vars.x_encoder_a_obs_n_26 = Vars.x_encoder_a_obs_n_25 .* Vars.x_encoder_a_obs_n_27;
NumDims.x_encoder_a_obs_n_26 = max(NumDims.x_encoder_a_obs_n_25, NumDims.x_encoder_a_obs_n_27);

% Clip:
Vars.x_encoder_a_obs_n_28 = min(Vars.x_encoder_a_obs_n_29, max(Vars.x_encoder_a_obs_n_30, Vars.x_encoder_a_obs_n_26));
NumDims.x_encoder_a_obs_n_28 = NumDims.x_encoder_a_obs_n_26;

% MatMul:
[Vars.x_encoder_a_obs_n_32, NumDims.x_encoder_a_obs_n_32] = onnxMatMul(Vars.x_encoder_a_obs_n_28, Vars.onnx__MatMul_941, NumDims.x_encoder_a_obs_n_28, NumDims.onnx__MatMul_941);

% Add:
Vars.x_encoder_a_obs_n_31 = Vars.alg_o_encoder_a_obs_ + Vars.x_encoder_a_obs_n_32;
NumDims.x_encoder_a_obs_n_31 = max(NumDims.alg_o_encoder_a_obs_, NumDims.x_encoder_a_obs_n_32);

% Reshape:
[shape, NumDims.x_encoder_a_Reshap_1] = prepareReshapeArgs(Vars.x_encoder_a_obs_n_31, Vars.x_encoder_a_Const_11, NumDims.x_encoder_a_obs_n_31, 0);
Vars.x_encoder_a_Reshap_1 = reshape(Vars.x_encoder_a_obs_n_31, shape{:});

% Shape:
[Vars.x_encoder_a_Shape_1_, NumDims.x_encoder_a_Shape_1_] = onnxShape(Vars.x_encoder_a_Mul_outp, NumDims.x_encoder_a_Mul_outp);

% Gather:
[Vars.x_encoder_a_Gather_2, NumDims.x_encoder_a_Gather_2] = onnxGather(Vars.x_encoder_a_Shape_1_, Vars.x_encoder_a_Const_12, 0, NumDims.x_encoder_a_Shape_1_, NumDims.x_encoder_a_Const_12);

% Cast:
Vars.x_encoder_a_Cast_2_o = cast(int64(extractdata(Vars.x_encoder_a_Gather_2)), 'like', Vars.x_encoder_a_Gather_2);
NumDims.x_encoder_a_Cast_2_o = NumDims.x_encoder_a_Gather_2;

% Range:
Vars.x_encoder_a_Range_ou = dlarray(Vars.x_encoder_a_Const_14:Vars.x_encoder_a_Const_15:Vars.x_encoder_a_Cast_2_o-sign(Vars.x_encoder_a_Const_15))';
NumDims.x_encoder_a_Range_ou = 1;

% Reshape:
[shape, NumDims.x_encoder_a_Reshap_2] = prepareReshapeArgs(Vars.x_encoder_a_Range_ou, Vars.x_encoder_a_Const_16, NumDims.x_encoder_a_Range_ou, 0);
Vars.x_encoder_a_Reshap_2 = reshape(Vars.x_encoder_a_Range_ou, shape{:});

% Cast:
Vars.x_encoder_a_Cast_3_o = cast(int64(extractdata(Vars.x_encoder_a_Sub_outp)), 'like', Vars.x_encoder_a_Sub_outp);
NumDims.x_encoder_a_Cast_3_o = NumDims.x_encoder_a_Sub_outp;

% Add:
Vars.x_encoder_a_Add_outp = Vars.x_encoder_a_Reshap_2 + Vars.x_encoder_a_Cast_3_o;
NumDims.x_encoder_a_Add_outp = max(NumDims.x_encoder_a_Reshap_2, NumDims.x_encoder_a_Cast_3_o);

% Shape:
[Vars.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Shape_2_] = onnxShape(Vars.x_encoder_a_Add_outp, NumDims.x_encoder_a_Add_outp);

% Shape:
[Vars.x_encoder_a_Shape_3_, NumDims.x_encoder_a_Shape_3_] = onnxShape(Vars.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Shape_2_);

% ConstantOfShape:
[Vars.x_encoder_a_Constant, NumDims.x_encoder_a_Constant] = onnxConstantOfShape(Vars.ConstantOfShapeValue1196, Vars.x_encoder_a_Shape_3_);

% Mul:
Vars.x_encoder_a_Mul_1_ou = Vars.x_encoder_a_Constant .* Vars.x_encoder_a_Const_17;
NumDims.x_encoder_a_Mul_1_ou = max(NumDims.x_encoder_a_Constant, NumDims.x_encoder_a_Const_17);

% Equal:
Vars.x_encoder_a_Equal_ou = Vars.x_encoder_a_Shape_2_ == Vars.x_encoder_a_Mul_1_ou;
NumDims.x_encoder_a_Equal_ou = max(NumDims.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Mul_1_ou);

% Where:
[Vars.x_encoder_a_Where_ou, NumDims.x_encoder_a_Where_ou] = onnxWhere(Vars.x_encoder_a_Equal_ou, Vars.x_encoder_a_Constant, Vars.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Equal_ou, NumDims.x_encoder_a_Constant, NumDims.x_encoder_a_Shape_2_);

% Expand:
[shape, NumDims.x_encoder_a_Expand_o] = prepareExpandArgs(Vars.x_encoder_a_Where_ou);
Vars.x_encoder_a_Expand_o = Vars.x_encoder_a_Reshap_2 + zeros(shape);

% Unsqueeze:
[shape, NumDims.x_encoder_a_Unsque_1] = prepareUnsqueezeArgs(Vars.x_encoder_a_Expand_o, Vars.UnsqueezeAxes1197, NumDims.x_encoder_a_Expand_o);
Vars.x_encoder_a_Unsque_1 = reshape(Vars.x_encoder_a_Expand_o, shape);

% Shape:
[Vars.x_encoder_a_Shape_4_, NumDims.x_encoder_a_Shape_4_] = onnxShape(Vars.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Shape_2_);

% ConstantOfShape:
[Vars.x_encoder_a_Const_1, NumDims.x_encoder_a_Const_1] = onnxConstantOfShape(Vars.ConstantOfShapeValue1198, Vars.x_encoder_a_Shape_4_);

% Mul:
Vars.x_encoder_a_Mul_2_ou = Vars.x_encoder_a_Const_1 .* Vars.x_encoder_a_Const_18;
NumDims.x_encoder_a_Mul_2_ou = max(NumDims.x_encoder_a_Const_1, NumDims.x_encoder_a_Const_18);

% Equal:
Vars.x_encoder_a_Equal_1_ = Vars.x_encoder_a_Shape_2_ == Vars.x_encoder_a_Mul_2_ou;
NumDims.x_encoder_a_Equal_1_ = max(NumDims.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Mul_2_ou);

% Where:
[Vars.x_encoder_a_Where_1_, NumDims.x_encoder_a_Where_1_] = onnxWhere(Vars.x_encoder_a_Equal_1_, Vars.x_encoder_a_Const_1, Vars.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Equal_1_, NumDims.x_encoder_a_Const_1, NumDims.x_encoder_a_Shape_2_);

% Expand:
[shape, NumDims.x_encoder_a_Expand_1] = prepareExpandArgs(Vars.x_encoder_a_Where_1_);
Vars.x_encoder_a_Expand_1 = Vars.x_encoder_a_Sub_outp + zeros(shape);

% Unsqueeze:
[shape, NumDims.x_encoder_a_Unsque_2] = prepareUnsqueezeArgs(Vars.x_encoder_a_Expand_1, Vars.UnsqueezeAxes1199, NumDims.x_encoder_a_Expand_1);
Vars.x_encoder_a_Unsque_2 = reshape(Vars.x_encoder_a_Expand_1, shape);

% Cast:
Vars.x_encoder_a_Cast_4_o = cast(int64(extractdata(Vars.x_encoder_a_Unsque_2)), 'like', Vars.x_encoder_a_Unsque_2);
NumDims.x_encoder_a_Cast_4_o = NumDims.x_encoder_a_Unsque_2;

% Concat:
[Vars.x_encoder_a_Concat_2, NumDims.x_encoder_a_Concat_2] = onnxConcat(-1, {Vars.x_encoder_a_Unsque_1, Vars.x_encoder_a_Cast_4_o}, [NumDims.x_encoder_a_Unsque_1, NumDims.x_encoder_a_Cast_4_o]);

% Shape:
[Vars.x_encoder_a_Shape_5_, NumDims.x_encoder_a_Shape_5_] = onnxShape(Vars.x_encoder_a_Mul_outp, NumDims.x_encoder_a_Mul_outp);

% Slice:
[Indices, NumDims.x_encoder_a_Slice_2_] = prepareSliceArgs(Vars.x_encoder_a_Shape_5_, Vars.x_encoder_a_Const_20, Vars.x_encoder_a_Const_21, Vars.x_encoder_a_Const_19, '', NumDims.x_encoder_a_Shape_5_);
Vars.x_encoder_a_Slice_2_ = subsref(Vars.x_encoder_a_Shape_5_, Indices);

% Concat:
[Vars.x_encoder_a_Concat_3, NumDims.x_encoder_a_Concat_3] = onnxConcat(0, {Vars.x_encoder_a_Shape_2_, Vars.x_encoder_a_Slice_2_}, [NumDims.x_encoder_a_Shape_2_, NumDims.x_encoder_a_Slice_2_]);

% Reshape:
[shape, NumDims.x_encoder_a_Reshap_3] = prepareReshapeArgs(Vars.x_encoder_a_Reshap_1, Vars.x_encoder_a_Concat_3, NumDims.x_encoder_a_Reshap_1, 0);
Vars.x_encoder_a_Reshap_3 = reshape(Vars.x_encoder_a_Reshap_1, shape{:});

% ScatterND:
[Vars.x_encoder_a_ScatterN, NumDims.x_encoder_a_ScatterN] = onnxScatterND(Vars.x_encoder_a_Mul_outp, Vars.x_encoder_a_Concat_2, Vars.x_encoder_a_Reshap_3, NumDims.x_encoder_a_Mul_outp, NumDims.x_encoder_a_Concat_2, NumDims.x_encoder_a_Reshap_3);

% Sub:
Vars.x_encoder_a_Sub_1_ou = Vars.x_encoder_a_Split__1 - Vars.x_encoder_a_Const_22;
NumDims.x_encoder_a_Sub_1_ou = max(NumDims.x_encoder_a_Split__1, NumDims.x_encoder_a_Const_22);

% Div:
Vars.x_encoder_a_Div_outp = Vars.x_encoder_a_Sub_1_ou ./ Vars.x_encoder_a_Const_23;
NumDims.x_encoder_a_Div_outp = max(NumDims.x_encoder_a_Sub_1_ou, NumDims.x_encoder_a_Const_23);

% Mul:
Vars.x_encoder_a_Mul_3_ou = Vars.x_encoder_a_Div_outp .* Vars.x_encoder_a_Const_25;
NumDims.x_encoder_a_Mul_3_ou = max(NumDims.x_encoder_a_Div_outp, NumDims.x_encoder_a_Const_25);

% Sub:
Vars.x_encoder_a_Sub_2_ou = Vars.x_encoder_a_Mul_3_ou - Vars.x_encoder_a_Const_26;
NumDims.x_encoder_a_Sub_2_ou = max(NumDims.x_encoder_a_Mul_3_ou, NumDims.x_encoder_a_Const_26);

% Tanh:
Vars.x_encoder_a_Tanh_out = tanh(Vars.x_encoder_a_ScatterN);
NumDims.x_encoder_a_Tanh_out = NumDims.x_encoder_a_ScatterN;

% Concat:
[Vars.x_encoder_a_Concat_4, NumDims.x_encoder_a_Concat_4] = onnxConcat(2, {Vars.x_encoder_a_Tanh_out, Vars.x_encoder_a_Sub_2_ou}, [NumDims.x_encoder_a_Tanh_out, NumDims.x_encoder_a_Sub_2_ou]);

% Shape:
[Vars.x_encoder_a_mode_243, NumDims.x_encoder_a_mode_243] = onnxShape(Vars.x_Split_output_3, NumDims.x_Split_output_3);

% Gather:
[Vars.x_encoder_a_model_53, NumDims.x_encoder_a_model_53] = onnxGather(Vars.x_encoder_a_mode_243, Vars.x_encoder_a_mode_75, 0, NumDims.x_encoder_a_mode_243, NumDims.x_encoder_a_mode_75);

% Shape:
[Vars.x_encoder_a_mode_234, NumDims.x_encoder_a_mode_234] = onnxShape(Vars.x_Split_output_3, NumDims.x_Split_output_3);

% Gather:
[Vars.x_encoder_a_model_44, NumDims.x_encoder_a_model_44] = onnxGather(Vars.x_encoder_a_mode_234, Vars.x_encoder_a_mode_18, 0, NumDims.x_encoder_a_mode_234, NumDims.x_encoder_a_mode_18);

% Unsqueeze:
[shape, NumDims.x_encoder_a_mode_320] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_53, Vars.UnsqueezeAxes1200, NumDims.x_encoder_a_model_53);
Vars.x_encoder_a_mode_320 = reshape(Vars.x_encoder_a_model_53, shape);

% Unsqueeze:
[shape, NumDims.x_encoder_a_model_Un] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_44, Vars.UnsqueezeAxes1201, NumDims.x_encoder_a_model_44);
Vars.x_encoder_a_model_Un = reshape(Vars.x_encoder_a_model_44, shape);

% Concat:
[Vars.x_encoder_a_mode_7, NumDims.x_encoder_a_mode_7] = onnxConcat(0, {Vars.x_encoder_a_mode_320, Vars.x_encoder_a_model_Un, Vars.x_encoder_a_mode_29}, [NumDims.x_encoder_a_mode_320, NumDims.x_encoder_a_model_Un, NumDims.x_encoder_a_mode_29]);

% Unsqueeze:
[shape, NumDims.x_encoder_a_mode_316] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_53, Vars.UnsqueezeAxes1202, NumDims.x_encoder_a_model_53);
Vars.x_encoder_a_mode_316 = reshape(Vars.x_encoder_a_model_53, shape);

% Unsqueeze:
[shape, NumDims.x_encoder_a_mode_317] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_44, Vars.UnsqueezeAxes1203, NumDims.x_encoder_a_model_44);
Vars.x_encoder_a_mode_317 = reshape(Vars.x_encoder_a_model_44, shape);

% Concat:
[Vars.x_encoder_a_model_Co, NumDims.x_encoder_a_model_Co] = onnxConcat(0, {Vars.x_encoder_a_mode_316, Vars.x_encoder_a_mode_317, Vars.x_encoder_a_mode_40}, [NumDims.x_encoder_a_mode_316, NumDims.x_encoder_a_mode_317, NumDims.x_encoder_a_mode_40]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_211] = prepareReshapeArgs(Vars.x_encoder_a_Concat_4, Vars.x_encoder_a_mode_7, NumDims.x_encoder_a_Concat_4, 0);
Vars.x_encoder_a_mode_211 = reshape(Vars.x_encoder_a_Concat_4, shape{:});

% Reshape:
[shape, NumDims.x_encoder_a_mode_202] = prepareReshapeArgs(Vars.x_Split_output_3, Vars.x_encoder_a_model_Co, NumDims.x_Split_output_3, 0);
Vars.x_encoder_a_mode_202 = reshape(Vars.x_Split_output_3, shape{:});

% ReduceSum:
dims = prepareReduceArgs(Vars.ReduceSumAxes1204, NumDims.x_encoder_a_mode_202);
Vars.x_encoder_a_model_Re = sum(Vars.x_encoder_a_mode_202, dims);
[Vars.x_encoder_a_model_Re, NumDims.x_encoder_a_model_Re] = onnxSqueeze(Vars.x_encoder_a_model_Re, Vars.ReduceSumAxes1204, NumDims.x_encoder_a_mode_202);

% Cast:
Vars.x_encoder_a_model_Ca = cast(int32(extractdata(Vars.x_encoder_a_model_Re)), 'like', Vars.x_encoder_a_model_Re);
NumDims.x_encoder_a_model_Ca = NumDims.x_encoder_a_model_Re;

% Reshape:
[shape, NumDims.x_encoder_a_mode_203] = prepareReshapeArgs(Vars.x_encoder_a_model_Ca, Vars.x_encoder_a_mode_51, NumDims.x_encoder_a_model_Ca, 0);
Vars.x_encoder_a_mode_203 = reshape(Vars.x_encoder_a_model_Ca, shape{:});

% Reshape:
[shape, NumDims.x_encoder_a_mode_204] = prepareReshapeArgs(Vars.x_Split_output_4, Vars.x_encoder_a_mode_62, NumDims.x_Split_output_4, 0);
Vars.x_encoder_a_mode_204 = reshape(Vars.x_Split_output_4, shape{:});

% Reshape:
[shape, NumDims.x_encoder_a_mode_205] = prepareReshapeArgs(Vars.x_Split_output_5, Vars.x_encoder_a_mode_71, NumDims.x_Split_output_5, 0);
Vars.x_encoder_a_mode_205 = reshape(Vars.x_Split_output_5, shape{:});

% Sub:
Vars.x_encoder_a_model_Su = Vars.x_encoder_a_mode_203 - Vars.x_encoder_a_mode_74;
NumDims.x_encoder_a_model_Su = max(NumDims.x_encoder_a_mode_203, NumDims.x_encoder_a_mode_74);

% Gather:
[Vars.x_encoder_a_model_45, NumDims.x_encoder_a_model_45] = onnxGather(Vars.x_encoder_a_mode_211, Vars.x_encoder_a_Const_34, 0, NumDims.x_encoder_a_mode_211, NumDims.x_encoder_a_Const_34);

% Gather:
[Vars.x_encoder_a_model_46, NumDims.x_encoder_a_model_46] = onnxGather(Vars.x_encoder_a_model_45, Vars.x_encoder_a_model_Su, 0, NumDims.x_encoder_a_model_45, NumDims.x_encoder_a_model_Su);

% Gemm:
[A, B, C, alpha, beta, NumDims.x_encoder_a_model_75] = prepareGemmArgs(Vars.x_encoder_a_model_46, Vars.alg_o_encoder_a_m_6, Vars.alg_o_encoder_a_m_3, Vars.Gemmalpha1205, Vars.Gemmbeta1206, 0, 1, NumDims.alg_o_encoder_a_m_3);
Vars.x_encoder_a_model_75 = alpha*B*A + beta*C;

% Gather:
[Vars.x_encoder_a_model_47, NumDims.x_encoder_a_model_47] = onnxGather(Vars.x_encoder_a_mode_204, Vars.x_encoder_a_Const_34, 0, NumDims.x_encoder_a_mode_204, NumDims.x_encoder_a_Const_34);

% MatMul:
[Vars.x_encoder_a_model_80, NumDims.x_encoder_a_model_80] = onnxMatMul(Vars.x_encoder_a_model_47, Vars.onnx__MatMul_944, NumDims.x_encoder_a_model_47, NumDims.onnx__MatMul_944);

% Add:
Vars.x_encoder_a_model_11 = Vars.alg_o_encoder_a_mode + Vars.x_encoder_a_model_80;
NumDims.x_encoder_a_model_11 = max(NumDims.alg_o_encoder_a_mode, NumDims.x_encoder_a_model_80);

% Add:
Vars.x_encoder_a_model_2 = Vars.x_encoder_a_model_75 + Vars.x_encoder_a_model_11;
NumDims.x_encoder_a_model_2 = max(NumDims.x_encoder_a_model_75, NumDims.x_encoder_a_model_11);

% Shape:
[Vars.x_encoder_a_mode_235, NumDims.x_encoder_a_mode_235] = onnxShape(Vars.x_encoder_a_model_2, NumDims.x_encoder_a_model_2);

% Gather:
[Vars.x_encoder_a_model_48, NumDims.x_encoder_a_model_48] = onnxGather(Vars.x_encoder_a_mode_235, Vars.x_encoder_a_mode_8, 0, NumDims.x_encoder_a_mode_235, NumDims.x_encoder_a_mode_8);

% Add:
Vars.x_encoder_a_model_3 = Vars.x_encoder_a_model_48 + Vars.x_encoder_a_mode_10;
NumDims.x_encoder_a_model_3 = max(NumDims.x_encoder_a_model_48, NumDims.x_encoder_a_mode_10);

% Div:
Vars.x_encoder_a_model__3 = fix(Vars.x_encoder_a_model_3 ./ Vars.x_encoder_a_mode_11);
NumDims.x_encoder_a_model__3 = max(NumDims.x_encoder_a_model_3, NumDims.x_encoder_a_mode_11);

% Mul:
Vars.x_encoder_a_mode_171 = Vars.x_encoder_a_model__3 .* Vars.x_encoder_a_mode_12;
NumDims.x_encoder_a_mode_171 = max(NumDims.x_encoder_a_model__3, NumDims.x_encoder_a_mode_12);

% Slice:
[Indices, NumDims.x_encoder_a_mode_288] = prepareSliceArgs(Vars.x_encoder_a_model_2, Vars.x_encoder_a_mode_9, Vars.x_encoder_a_mode_171, Vars.x_encoder_a_mode_8, '', NumDims.x_encoder_a_model_2);
Vars.x_encoder_a_mode_288 = subsref(Vars.x_encoder_a_model_2, Indices);

% Mul:
Vars.x_encoder_a_mode_161 = Vars.x_encoder_a_model__3 .* Vars.x_encoder_a_mode_13;
NumDims.x_encoder_a_mode_161 = max(NumDims.x_encoder_a_model__3, NumDims.x_encoder_a_mode_13);

% Slice:
[Indices, NumDims.x_encoder_a_mode_279] = prepareSliceArgs(Vars.x_encoder_a_model_2, Vars.x_encoder_a_mode_171, Vars.x_encoder_a_mode_161, Vars.x_encoder_a_mode_8, '', NumDims.x_encoder_a_model_2);
Vars.x_encoder_a_mode_279 = subsref(Vars.x_encoder_a_model_2, Indices);

% Mul:
Vars.x_encoder_a_mode_163 = Vars.x_encoder_a_model__3 .* Vars.x_encoder_a_mode_14;
NumDims.x_encoder_a_mode_163 = max(NumDims.x_encoder_a_model__3, NumDims.x_encoder_a_mode_14);

% Slice:
[Indices, NumDims.x_encoder_a_mode_280] = prepareSliceArgs(Vars.x_encoder_a_model_2, Vars.x_encoder_a_mode_161, Vars.x_encoder_a_mode_163, Vars.x_encoder_a_mode_8, '', NumDims.x_encoder_a_model_2);
Vars.x_encoder_a_mode_280 = subsref(Vars.x_encoder_a_model_2, Indices);

% Mul:
Vars.x_encoder_a_mode_164 = Vars.x_encoder_a_model__3 .* Vars.x_encoder_a_mode_15;
NumDims.x_encoder_a_mode_164 = max(NumDims.x_encoder_a_model__3, NumDims.x_encoder_a_mode_15);

% Slice:
[Indices, NumDims.x_encoder_a_mode_281] = prepareSliceArgs(Vars.x_encoder_a_model_2, Vars.x_encoder_a_mode_163, Vars.x_encoder_a_mode_164, Vars.x_encoder_a_mode_8, '', NumDims.x_encoder_a_model_2);
Vars.x_encoder_a_mode_281 = subsref(Vars.x_encoder_a_model_2, Indices);

% Sigmoid:
Vars.x_encoder_a_mode_264 = sigmoid(Vars.x_encoder_a_mode_288);
NumDims.x_encoder_a_mode_264 = NumDims.x_encoder_a_mode_288;

% Sigmoid:
Vars.x_encoder_a_model_Si = sigmoid(Vars.x_encoder_a_mode_279);
NumDims.x_encoder_a_model_Si = NumDims.x_encoder_a_mode_279;

% Tanh:
Vars.x_encoder_a_mode_309 = tanh(Vars.x_encoder_a_mode_280);
NumDims.x_encoder_a_mode_309 = NumDims.x_encoder_a_mode_280;

% Sigmoid:
Vars.x_encoder_a_mode_257 = sigmoid(Vars.x_encoder_a_mode_281);
NumDims.x_encoder_a_mode_257 = NumDims.x_encoder_a_mode_281;

% Gather:
[Vars.x_encoder_a_model_49, NumDims.x_encoder_a_model_49] = onnxGather(Vars.x_encoder_a_mode_205, Vars.x_encoder_a_Const_34, 0, NumDims.x_encoder_a_mode_205, NumDims.x_encoder_a_Const_34);

% Mul:
Vars.x_encoder_a_mode_165 = Vars.x_encoder_a_model_Si .* Vars.x_encoder_a_model_49;
NumDims.x_encoder_a_mode_165 = max(NumDims.x_encoder_a_model_Si, NumDims.x_encoder_a_model_49);

% Mul:
Vars.x_encoder_a_mode_166 = Vars.x_encoder_a_mode_264 .* Vars.x_encoder_a_mode_309;
NumDims.x_encoder_a_mode_166 = max(NumDims.x_encoder_a_mode_264, NumDims.x_encoder_a_mode_309);

% Add:
Vars.x_encoder_a_model_4 = Vars.x_encoder_a_mode_165 + Vars.x_encoder_a_mode_166;
NumDims.x_encoder_a_model_4 = max(NumDims.x_encoder_a_mode_165, NumDims.x_encoder_a_mode_166);

% Reshape:
[shape, NumDims.x_encoder_a_mode_206] = prepareReshapeArgs(Vars.x_encoder_a_model_4, Vars.x_encoder_a_mode_16, NumDims.x_encoder_a_model_4, 0);
Vars.x_encoder_a_mode_206 = reshape(Vars.x_encoder_a_model_4, shape{:});

% Expand:
[shape, NumDims.x_encoder_a_model_28] = prepareExpandArgs(Vars.x_encoder_a_mode_17);
Vars.x_encoder_a_model_28 = Vars.x_encoder_a_mode_206 + zeros(shape);

% Reshape:
[shape, NumDims.x_encoder_a_mode_207] = prepareReshapeArgs(Vars.x_encoder_a_model_28, Vars.x_encoder_a_mode_20, NumDims.x_encoder_a_model_28, 0);
Vars.x_encoder_a_mode_207 = reshape(Vars.x_encoder_a_model_28, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_88, NumDims.x_encoder_a_model_88] = onnxScatterND(Vars.x_encoder_a_mode_73, Vars.x_encoder_a_mode_19, Vars.x_encoder_a_mode_207, NumDims.x_encoder_a_mode_73, NumDims.x_encoder_a_mode_19, NumDims.x_encoder_a_mode_207);

% Gather:
[Vars.x_encoder_a_model_50, NumDims.x_encoder_a_model_50] = onnxGather(Vars.x_encoder_a_model_88, Vars.x_encoder_a_Const_34, 0, NumDims.x_encoder_a_model_88, NumDims.x_encoder_a_Const_34);

% Tanh:
Vars.x_encoder_a_model_Ta = tanh(Vars.x_encoder_a_model_50);
NumDims.x_encoder_a_model_Ta = NumDims.x_encoder_a_model_50;

% Mul:
Vars.x_encoder_a_mode_167 = Vars.x_encoder_a_mode_257 .* Vars.x_encoder_a_model_Ta;
NumDims.x_encoder_a_mode_167 = max(NumDims.x_encoder_a_mode_257, NumDims.x_encoder_a_model_Ta);

% Reshape:
[shape, NumDims.x_encoder_a_mode_208] = prepareReshapeArgs(Vars.x_encoder_a_mode_167, Vars.x_encoder_a_mode_21, NumDims.x_encoder_a_mode_167, 0);
Vars.x_encoder_a_mode_208 = reshape(Vars.x_encoder_a_mode_167, shape{:});

% Expand:
[shape, NumDims.x_encoder_a_model_Ex] = prepareExpandArgs(Vars.x_encoder_a_mode_22);
Vars.x_encoder_a_model_Ex = Vars.x_encoder_a_mode_208 + zeros(shape);

% Reshape:
[shape, NumDims.x_encoder_a_mode_209] = prepareReshapeArgs(Vars.x_encoder_a_model_Ex, Vars.x_encoder_a_mode_24, NumDims.x_encoder_a_model_Ex, 0);
Vars.x_encoder_a_mode_209 = reshape(Vars.x_encoder_a_model_Ex, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_Sc, NumDims.x_encoder_a_model_Sc] = onnxScatterND(Vars.x_encoder_a_mode_72, Vars.x_encoder_a_mode_23, Vars.x_encoder_a_mode_209, NumDims.x_encoder_a_mode_72, NumDims.x_encoder_a_mode_23, NumDims.x_encoder_a_mode_209);

% Gemm:
[A, B, C, alpha, beta, NumDims.x_encoder_a_model_Ge] = prepareGemmArgs(Vars.x_encoder_a_mode_167, Vars.alg_o_encoder_a_m_7, Vars.alg_o_encoder_a_m_4, Vars.Gemmalpha1207, Vars.Gemmbeta1208, 0, 1, NumDims.alg_o_encoder_a_m_4);
Vars.x_encoder_a_model_Ge = alpha*B*A + beta*C;

% Gather:
[Vars.x_encoder_a_model_51, NumDims.x_encoder_a_model_51] = onnxGather(Vars.x_encoder_a_mode_204, Vars.x_Constant_output_0, 0, NumDims.x_encoder_a_mode_204, NumDims.x_Constant_output_0);

% MatMul:
[Vars.x_encoder_a_model_Ma, NumDims.x_encoder_a_model_Ma] = onnxMatMul(Vars.x_encoder_a_model_51, Vars.onnx__MatMul_957, NumDims.x_encoder_a_model_51, NumDims.onnx__MatMul_957);

% Add:
Vars.x_encoder_a_model_5 = Vars.alg_o_encoder_a_m_1 + Vars.x_encoder_a_model_Ma;
NumDims.x_encoder_a_model_5 = max(NumDims.alg_o_encoder_a_m_1, NumDims.x_encoder_a_model_Ma);

% Add:
Vars.x_encoder_a_model_6 = Vars.x_encoder_a_model_Ge + Vars.x_encoder_a_model_5;
NumDims.x_encoder_a_model_6 = max(NumDims.x_encoder_a_model_Ge, NumDims.x_encoder_a_model_5);

% Shape:
[Vars.x_encoder_a_mode_236, NumDims.x_encoder_a_mode_236] = onnxShape(Vars.x_encoder_a_model_6, NumDims.x_encoder_a_model_6);

% Gather:
[Vars.x_encoder_a_model_52, NumDims.x_encoder_a_model_52] = onnxGather(Vars.x_encoder_a_mode_236, Vars.x_encoder_a_mode_25, 0, NumDims.x_encoder_a_mode_236, NumDims.x_encoder_a_mode_25);

% Add:
Vars.x_encoder_a_model_7 = Vars.x_encoder_a_model_52 + Vars.x_encoder_a_mode_27;
NumDims.x_encoder_a_model_7 = max(NumDims.x_encoder_a_model_52, NumDims.x_encoder_a_mode_27);

% Div:
Vars.x_encoder_a_model_Di = fix(Vars.x_encoder_a_model_7 ./ Vars.x_encoder_a_mode_28);
NumDims.x_encoder_a_model_Di = max(NumDims.x_encoder_a_model_7, NumDims.x_encoder_a_mode_28);

% Mul:
Vars.x_encoder_a_mode_168 = Vars.x_encoder_a_model_Di .* Vars.x_encoder_a_mode_30;
NumDims.x_encoder_a_mode_168 = max(NumDims.x_encoder_a_model_Di, NumDims.x_encoder_a_mode_30);

% Slice:
[Indices, NumDims.x_encoder_a_mode_282] = prepareSliceArgs(Vars.x_encoder_a_model_6, Vars.x_encoder_a_mode_26, Vars.x_encoder_a_mode_168, Vars.x_encoder_a_mode_25, '', NumDims.x_encoder_a_model_6);
Vars.x_encoder_a_mode_282 = subsref(Vars.x_encoder_a_model_6, Indices);

% Mul:
Vars.x_encoder_a_mode_169 = Vars.x_encoder_a_model_Di .* Vars.x_encoder_a_mode_31;
NumDims.x_encoder_a_mode_169 = max(NumDims.x_encoder_a_model_Di, NumDims.x_encoder_a_mode_31);

% Slice:
[Indices, NumDims.x_encoder_a_mode_283] = prepareSliceArgs(Vars.x_encoder_a_model_6, Vars.x_encoder_a_mode_168, Vars.x_encoder_a_mode_169, Vars.x_encoder_a_mode_25, '', NumDims.x_encoder_a_model_6);
Vars.x_encoder_a_mode_283 = subsref(Vars.x_encoder_a_model_6, Indices);

% Mul:
Vars.x_encoder_a_mode_170 = Vars.x_encoder_a_model_Di .* Vars.x_encoder_a_mode_32;
NumDims.x_encoder_a_mode_170 = max(NumDims.x_encoder_a_model_Di, NumDims.x_encoder_a_mode_32);

% Slice:
[Indices, NumDims.x_encoder_a_mode_284] = prepareSliceArgs(Vars.x_encoder_a_model_6, Vars.x_encoder_a_mode_169, Vars.x_encoder_a_mode_170, Vars.x_encoder_a_mode_25, '', NumDims.x_encoder_a_model_6);
Vars.x_encoder_a_mode_284 = subsref(Vars.x_encoder_a_model_6, Indices);

% Mul:
Vars.x_encoder_a_model_Mu = Vars.x_encoder_a_model_Di .* Vars.x_encoder_a_mode_33;
NumDims.x_encoder_a_model_Mu = max(NumDims.x_encoder_a_model_Di, NumDims.x_encoder_a_mode_33);

% Slice:
[Indices, NumDims.x_encoder_a_mode_285] = prepareSliceArgs(Vars.x_encoder_a_model_6, Vars.x_encoder_a_mode_170, Vars.x_encoder_a_model_Mu, Vars.x_encoder_a_mode_25, '', NumDims.x_encoder_a_model_6);
Vars.x_encoder_a_mode_285 = subsref(Vars.x_encoder_a_model_6, Indices);

% Sigmoid:
Vars.x_encoder_a_mode_258 = sigmoid(Vars.x_encoder_a_mode_282);
NumDims.x_encoder_a_mode_258 = NumDims.x_encoder_a_mode_282;

% Sigmoid:
Vars.x_encoder_a_mode_259 = sigmoid(Vars.x_encoder_a_mode_283);
NumDims.x_encoder_a_mode_259 = NumDims.x_encoder_a_mode_283;

% Tanh:
Vars.x_encoder_a_mode_305 = tanh(Vars.x_encoder_a_mode_284);
NumDims.x_encoder_a_mode_305 = NumDims.x_encoder_a_mode_284;

% Sigmoid:
Vars.x_encoder_a_mode_260 = sigmoid(Vars.x_encoder_a_mode_285);
NumDims.x_encoder_a_mode_260 = NumDims.x_encoder_a_mode_285;

% Gather:
[Vars.x_encoder_a_model_Ga, NumDims.x_encoder_a_model_Ga] = onnxGather(Vars.x_encoder_a_mode_205, Vars.x_Constant_output_0, 0, NumDims.x_encoder_a_mode_205, NumDims.x_Constant_output_0);

% Mul:
Vars.x_encoder_a_mode_152 = Vars.x_encoder_a_mode_259 .* Vars.x_encoder_a_model_Ga;
NumDims.x_encoder_a_mode_152 = max(NumDims.x_encoder_a_mode_259, NumDims.x_encoder_a_model_Ga);

% Mul:
Vars.x_encoder_a_mode_153 = Vars.x_encoder_a_mode_258 .* Vars.x_encoder_a_mode_305;
NumDims.x_encoder_a_mode_153 = max(NumDims.x_encoder_a_mode_258, NumDims.x_encoder_a_mode_305);

% Add:
Vars.x_encoder_a_model_8 = Vars.x_encoder_a_mode_152 + Vars.x_encoder_a_mode_153;
NumDims.x_encoder_a_model_8 = max(NumDims.x_encoder_a_mode_152, NumDims.x_encoder_a_mode_153);

% Gather:
[Vars.x_encoder_a_model_35, NumDims.x_encoder_a_model_35] = onnxGather(Vars.x_encoder_a_model_88, Vars.x_Constant_output_0, 0, NumDims.x_encoder_a_model_88, NumDims.x_Constant_output_0);

% Reshape:
[shape, NumDims.x_encoder_a_mode_210] = prepareReshapeArgs(Vars.x_encoder_a_model_8, Vars.x_encoder_a_mode_34, NumDims.x_encoder_a_model_8, 0);
Vars.x_encoder_a_mode_210 = reshape(Vars.x_encoder_a_model_8, shape{:});

% Shape:
[Vars.x_encoder_a_mode_237, NumDims.x_encoder_a_mode_237] = onnxShape(Vars.x_encoder_a_model_35, NumDims.x_encoder_a_model_35);

% Expand:
[shape, NumDims.x_encoder_a_model_24] = prepareExpandArgs(Vars.x_encoder_a_mode_237);
Vars.x_encoder_a_model_24 = Vars.x_encoder_a_mode_210 + zeros(shape);

% Shape:
[Vars.x_encoder_a_mode_238, NumDims.x_encoder_a_mode_238] = onnxShape(Vars.x_encoder_a_model_88, NumDims.x_encoder_a_model_88);

% Slice:
[Indices, NumDims.x_encoder_a_mode_286] = prepareSliceArgs(Vars.x_encoder_a_mode_238, Vars.x_encoder_a_mode_38, Vars.x_encoder_a_mode_39, Vars.x_encoder_a_mode_37, '', NumDims.x_encoder_a_mode_238);
Vars.x_encoder_a_mode_286 = subsref(Vars.x_encoder_a_mode_238, Indices);

% Concat:
[Vars.x_encoder_a_mode_1, NumDims.x_encoder_a_mode_1] = onnxConcat(0, {Vars.x_encoder_a_mode_35, Vars.x_encoder_a_mode_286}, [NumDims.x_encoder_a_mode_35, NumDims.x_encoder_a_mode_286]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_193] = prepareReshapeArgs(Vars.x_encoder_a_model_24, Vars.x_encoder_a_mode_1, NumDims.x_encoder_a_model_24, 0);
Vars.x_encoder_a_mode_193 = reshape(Vars.x_encoder_a_model_24, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_84, NumDims.x_encoder_a_model_84] = onnxScatterND(Vars.x_encoder_a_model_88, Vars.x_encoder_a_mode_36, Vars.x_encoder_a_mode_193, NumDims.x_encoder_a_model_88, NumDims.x_encoder_a_mode_36, NumDims.x_encoder_a_mode_193);

% Gather:
[Vars.x_encoder_a_model_36, NumDims.x_encoder_a_model_36] = onnxGather(Vars.x_encoder_a_model_84, Vars.x_Constant_output_0, 0, NumDims.x_encoder_a_model_84, NumDims.x_Constant_output_0);

% Tanh:
Vars.x_encoder_a_mode_306 = tanh(Vars.x_encoder_a_model_36);
NumDims.x_encoder_a_mode_306 = NumDims.x_encoder_a_model_36;

% Mul:
Vars.x_encoder_a_mode_154 = Vars.x_encoder_a_mode_260 .* Vars.x_encoder_a_mode_306;
NumDims.x_encoder_a_mode_154 = max(NumDims.x_encoder_a_mode_260, NumDims.x_encoder_a_mode_306);

% Gather:
[Vars.x_encoder_a_model_37, NumDims.x_encoder_a_model_37] = onnxGather(Vars.x_encoder_a_model_Sc, Vars.x_Constant_output_0, 0, NumDims.x_encoder_a_model_Sc, NumDims.x_Constant_output_0);

% Reshape:
[shape, NumDims.x_encoder_a_mode_194] = prepareReshapeArgs(Vars.x_encoder_a_mode_154, Vars.x_encoder_a_mode_41, NumDims.x_encoder_a_mode_154, 0);
Vars.x_encoder_a_mode_194 = reshape(Vars.x_encoder_a_mode_154, shape{:});

% Shape:
[Vars.x_encoder_a_mode_239, NumDims.x_encoder_a_mode_239] = onnxShape(Vars.x_encoder_a_model_37, NumDims.x_encoder_a_model_37);

% Expand:
[shape, NumDims.x_encoder_a_model_25] = prepareExpandArgs(Vars.x_encoder_a_mode_239);
Vars.x_encoder_a_model_25 = Vars.x_encoder_a_mode_194 + zeros(shape);

% Shape:
[Vars.x_encoder_a_mode_240, NumDims.x_encoder_a_mode_240] = onnxShape(Vars.x_encoder_a_model_Sc, NumDims.x_encoder_a_model_Sc);

% Slice:
[Indices, NumDims.x_encoder_a_mode_287] = prepareSliceArgs(Vars.x_encoder_a_mode_240, Vars.x_encoder_a_mode_45, Vars.x_encoder_a_mode_46, Vars.x_encoder_a_mode_44, '', NumDims.x_encoder_a_mode_240);
Vars.x_encoder_a_mode_287 = subsref(Vars.x_encoder_a_mode_240, Indices);

% Concat:
[Vars.x_encoder_a_mode_2, NumDims.x_encoder_a_mode_2] = onnxConcat(0, {Vars.x_encoder_a_mode_42, Vars.x_encoder_a_mode_287}, [NumDims.x_encoder_a_mode_42, NumDims.x_encoder_a_mode_287]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_195] = prepareReshapeArgs(Vars.x_encoder_a_model_25, Vars.x_encoder_a_mode_2, NumDims.x_encoder_a_model_25, 0);
Vars.x_encoder_a_mode_195 = reshape(Vars.x_encoder_a_model_25, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_85, NumDims.x_encoder_a_model_85] = onnxScatterND(Vars.x_encoder_a_model_Sc, Vars.x_encoder_a_mode_43, Vars.x_encoder_a_mode_195, NumDims.x_encoder_a_model_Sc, NumDims.x_encoder_a_mode_43, NumDims.x_encoder_a_mode_195);

% Gemm:
[A, B, C, alpha, beta, NumDims.x_encoder_a_model_74] = prepareGemmArgs(Vars.x_encoder_a_mode_154, Vars.alg_o_encoder_a_m_8, Vars.alg_o_encoder_a_m_5, Vars.Gemmalpha1209, Vars.Gemmbeta1210, 0, 1, NumDims.alg_o_encoder_a_m_5);
Vars.x_encoder_a_model_74 = alpha*B*A + beta*C;

% Gather:
[Vars.x_encoder_a_model_38, NumDims.x_encoder_a_model_38] = onnxGather(Vars.x_encoder_a_mode_204, Vars.x_encoder_a_Const_5, 0, NumDims.x_encoder_a_mode_204, NumDims.x_encoder_a_Const_5);

% MatMul:
[Vars.x_encoder_a_model_79, NumDims.x_encoder_a_model_79] = onnxMatMul(Vars.x_encoder_a_model_38, Vars.onnx__MatMul_962, NumDims.x_encoder_a_model_38, NumDims.onnx__MatMul_962);

% Add:
Vars.x_encoder_a_model_9 = Vars.alg_o_encoder_a_m_2 + Vars.x_encoder_a_model_79;
NumDims.x_encoder_a_model_9 = max(NumDims.alg_o_encoder_a_m_2, NumDims.x_encoder_a_model_79);

% Add:
Vars.x_encoder_a_model_10 = Vars.x_encoder_a_model_74 + Vars.x_encoder_a_model_9;
NumDims.x_encoder_a_model_10 = max(NumDims.x_encoder_a_model_74, NumDims.x_encoder_a_model_9);

% Shape:
[Vars.x_encoder_a_mode_241, NumDims.x_encoder_a_mode_241] = onnxShape(Vars.x_encoder_a_model_10, NumDims.x_encoder_a_model_10);

% Gather:
[Vars.x_encoder_a_model_39, NumDims.x_encoder_a_model_39] = onnxGather(Vars.x_encoder_a_mode_241, Vars.x_encoder_a_mode_47, 0, NumDims.x_encoder_a_mode_241, NumDims.x_encoder_a_mode_47);

% Add:
Vars.x_encoder_a_model_Ad = Vars.x_encoder_a_model_39 + Vars.x_encoder_a_mode_49;
NumDims.x_encoder_a_model_Ad = max(NumDims.x_encoder_a_model_39, NumDims.x_encoder_a_mode_49);

% Div:
Vars.x_encoder_a_model__2 = fix(Vars.x_encoder_a_model_Ad ./ Vars.x_encoder_a_mode_50);
NumDims.x_encoder_a_model__2 = max(NumDims.x_encoder_a_model_Ad, NumDims.x_encoder_a_mode_50);

% Mul:
Vars.x_encoder_a_mode_155 = Vars.x_encoder_a_model__2 .* Vars.x_encoder_a_mode_52;
NumDims.x_encoder_a_mode_155 = max(NumDims.x_encoder_a_model__2, NumDims.x_encoder_a_mode_52);

% Slice:
[Indices, NumDims.x_encoder_a_model_Sl] = prepareSliceArgs(Vars.x_encoder_a_model_10, Vars.x_encoder_a_mode_48, Vars.x_encoder_a_mode_155, Vars.x_encoder_a_mode_47, '', NumDims.x_encoder_a_model_10);
Vars.x_encoder_a_model_Sl = subsref(Vars.x_encoder_a_model_10, Indices);

% Mul:
Vars.x_encoder_a_mode_156 = Vars.x_encoder_a_model__2 .* Vars.x_encoder_a_mode_53;
NumDims.x_encoder_a_mode_156 = max(NumDims.x_encoder_a_model__2, NumDims.x_encoder_a_mode_53);

% Slice:
[Indices, NumDims.x_encoder_a_mode_274] = prepareSliceArgs(Vars.x_encoder_a_model_10, Vars.x_encoder_a_mode_155, Vars.x_encoder_a_mode_156, Vars.x_encoder_a_mode_47, '', NumDims.x_encoder_a_model_10);
Vars.x_encoder_a_mode_274 = subsref(Vars.x_encoder_a_model_10, Indices);

% Mul:
Vars.x_encoder_a_mode_157 = Vars.x_encoder_a_model__2 .* Vars.x_encoder_a_mode_54;
NumDims.x_encoder_a_mode_157 = max(NumDims.x_encoder_a_model__2, NumDims.x_encoder_a_mode_54);

% Slice:
[Indices, NumDims.x_encoder_a_mode_275] = prepareSliceArgs(Vars.x_encoder_a_model_10, Vars.x_encoder_a_mode_156, Vars.x_encoder_a_mode_157, Vars.x_encoder_a_mode_47, '', NumDims.x_encoder_a_model_10);
Vars.x_encoder_a_mode_275 = subsref(Vars.x_encoder_a_model_10, Indices);

% Mul:
Vars.x_encoder_a_mode_158 = Vars.x_encoder_a_model__2 .* Vars.x_encoder_a_mode_55;
NumDims.x_encoder_a_mode_158 = max(NumDims.x_encoder_a_model__2, NumDims.x_encoder_a_mode_55);

% Slice:
[Indices, NumDims.x_encoder_a_mode_276] = prepareSliceArgs(Vars.x_encoder_a_model_10, Vars.x_encoder_a_mode_157, Vars.x_encoder_a_mode_158, Vars.x_encoder_a_mode_47, '', NumDims.x_encoder_a_model_10);
Vars.x_encoder_a_mode_276 = subsref(Vars.x_encoder_a_model_10, Indices);

% Sigmoid:
Vars.x_encoder_a_mode_261 = sigmoid(Vars.x_encoder_a_model_Sl);
NumDims.x_encoder_a_mode_261 = NumDims.x_encoder_a_model_Sl;

% Sigmoid:
Vars.x_encoder_a_mode_262 = sigmoid(Vars.x_encoder_a_mode_274);
NumDims.x_encoder_a_mode_262 = NumDims.x_encoder_a_mode_274;

% Tanh:
Vars.x_encoder_a_mode_307 = tanh(Vars.x_encoder_a_mode_275);
NumDims.x_encoder_a_mode_307 = NumDims.x_encoder_a_mode_275;

% Sigmoid:
Vars.x_encoder_a_mode_263 = sigmoid(Vars.x_encoder_a_mode_276);
NumDims.x_encoder_a_mode_263 = NumDims.x_encoder_a_mode_276;

% Gather:
[Vars.x_encoder_a_model_40, NumDims.x_encoder_a_model_40] = onnxGather(Vars.x_encoder_a_mode_205, Vars.x_encoder_a_Const_5, 0, NumDims.x_encoder_a_mode_205, NumDims.x_encoder_a_Const_5);

% Mul:
Vars.x_encoder_a_mode_159 = Vars.x_encoder_a_mode_262 .* Vars.x_encoder_a_model_40;
NumDims.x_encoder_a_mode_159 = max(NumDims.x_encoder_a_mode_262, NumDims.x_encoder_a_model_40);

% Mul:
Vars.x_encoder_a_mode_160 = Vars.x_encoder_a_mode_261 .* Vars.x_encoder_a_mode_307;
NumDims.x_encoder_a_mode_160 = max(NumDims.x_encoder_a_mode_261, NumDims.x_encoder_a_mode_307);

% Add:
Vars.x_encoder_a_model_1 = Vars.x_encoder_a_mode_159 + Vars.x_encoder_a_mode_160;
NumDims.x_encoder_a_model_1 = max(NumDims.x_encoder_a_mode_159, NumDims.x_encoder_a_mode_160);

% Gather:
[Vars.x_encoder_a_model_41, NumDims.x_encoder_a_model_41] = onnxGather(Vars.x_encoder_a_model_84, Vars.x_encoder_a_Const_5, 0, NumDims.x_encoder_a_model_84, NumDims.x_encoder_a_Const_5);

% Reshape:
[shape, NumDims.x_encoder_a_mode_196] = prepareReshapeArgs(Vars.x_encoder_a_model_1, Vars.x_encoder_a_mode_56, NumDims.x_encoder_a_model_1, 0);
Vars.x_encoder_a_mode_196 = reshape(Vars.x_encoder_a_model_1, shape{:});

% Shape:
[Vars.x_encoder_a_mode_242, NumDims.x_encoder_a_mode_242] = onnxShape(Vars.x_encoder_a_model_41, NumDims.x_encoder_a_model_41);

% Expand:
[shape, NumDims.x_encoder_a_model_26] = prepareExpandArgs(Vars.x_encoder_a_mode_242);
Vars.x_encoder_a_model_26 = Vars.x_encoder_a_mode_196 + zeros(shape);

% Shape:
[Vars.x_encoder_a_model_Sh, NumDims.x_encoder_a_model_Sh] = onnxShape(Vars.x_encoder_a_model_84, NumDims.x_encoder_a_model_84);

% Slice:
[Indices, NumDims.x_encoder_a_mode_277] = prepareSliceArgs(Vars.x_encoder_a_model_Sh, Vars.x_encoder_a_mode_60, Vars.x_encoder_a_mode_61, Vars.x_encoder_a_mode_59, '', NumDims.x_encoder_a_model_Sh);
Vars.x_encoder_a_mode_277 = subsref(Vars.x_encoder_a_model_Sh, Indices);

% Concat:
[Vars.x_encoder_a_mode_3, NumDims.x_encoder_a_mode_3] = onnxConcat(0, {Vars.x_encoder_a_mode_57, Vars.x_encoder_a_mode_277}, [NumDims.x_encoder_a_mode_57, NumDims.x_encoder_a_mode_277]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_197] = prepareReshapeArgs(Vars.x_encoder_a_model_26, Vars.x_encoder_a_mode_3, NumDims.x_encoder_a_model_26, 0);
Vars.x_encoder_a_mode_197 = reshape(Vars.x_encoder_a_model_26, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_86, NumDims.x_encoder_a_model_86] = onnxScatterND(Vars.x_encoder_a_model_84, Vars.x_encoder_a_mode_58, Vars.x_encoder_a_mode_197, NumDims.x_encoder_a_model_84, NumDims.x_encoder_a_mode_58, NumDims.x_encoder_a_mode_197);

% Gather:
[Vars.x_encoder_a_model_42, NumDims.x_encoder_a_model_42] = onnxGather(Vars.x_encoder_a_model_86, Vars.x_encoder_a_Const_5, 0, NumDims.x_encoder_a_model_86, NumDims.x_encoder_a_Const_5);

% Tanh:
Vars.x_encoder_a_mode_308 = tanh(Vars.x_encoder_a_model_42);
NumDims.x_encoder_a_mode_308 = NumDims.x_encoder_a_model_42;

% Mul:
Vars.x_encoder_a_mode_162 = Vars.x_encoder_a_mode_263 .* Vars.x_encoder_a_mode_308;
NumDims.x_encoder_a_mode_162 = max(NumDims.x_encoder_a_mode_263, NumDims.x_encoder_a_mode_308);

% Gather:
[Vars.x_encoder_a_model_43, NumDims.x_encoder_a_model_43] = onnxGather(Vars.x_encoder_a_model_85, Vars.x_encoder_a_Const_5, 0, NumDims.x_encoder_a_model_85, NumDims.x_encoder_a_Const_5);

% Reshape:
[shape, NumDims.x_encoder_a_mode_198] = prepareReshapeArgs(Vars.x_encoder_a_mode_162, Vars.x_encoder_a_mode_63, NumDims.x_encoder_a_mode_162, 0);
Vars.x_encoder_a_mode_198 = reshape(Vars.x_encoder_a_mode_162, shape{:});

% Shape:
[Vars.x_encoder_a_mode_232, NumDims.x_encoder_a_mode_232] = onnxShape(Vars.x_encoder_a_model_43, NumDims.x_encoder_a_model_43);

% Expand:
[shape, NumDims.x_encoder_a_model_27] = prepareExpandArgs(Vars.x_encoder_a_mode_232);
Vars.x_encoder_a_model_27 = Vars.x_encoder_a_mode_198 + zeros(shape);

% Shape:
[Vars.x_encoder_a_mode_233, NumDims.x_encoder_a_mode_233] = onnxShape(Vars.x_encoder_a_model_85, NumDims.x_encoder_a_model_85);

% Slice:
[Indices, NumDims.x_encoder_a_mode_278] = prepareSliceArgs(Vars.x_encoder_a_mode_233, Vars.x_encoder_a_mode_67, Vars.x_encoder_a_mode_68, Vars.x_encoder_a_mode_66, '', NumDims.x_encoder_a_mode_233);
Vars.x_encoder_a_mode_278 = subsref(Vars.x_encoder_a_mode_233, Indices);

% Concat:
[Vars.x_encoder_a_mode_4, NumDims.x_encoder_a_mode_4] = onnxConcat(0, {Vars.x_encoder_a_mode_64, Vars.x_encoder_a_mode_278}, [NumDims.x_encoder_a_mode_64, NumDims.x_encoder_a_mode_278]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_199] = prepareReshapeArgs(Vars.x_encoder_a_model_27, Vars.x_encoder_a_mode_4, NumDims.x_encoder_a_model_27, 0);
Vars.x_encoder_a_mode_199 = reshape(Vars.x_encoder_a_model_27, shape{:});

% ScatterND:
[Vars.x_encoder_a_model_87, NumDims.x_encoder_a_model_87] = onnxScatterND(Vars.x_encoder_a_model_85, Vars.x_encoder_a_mode_65, Vars.x_encoder_a_mode_199, NumDims.x_encoder_a_model_85, NumDims.x_encoder_a_mode_65, NumDims.x_encoder_a_mode_199);

% Unsqueeze:
[shape, NumDims.x_encoder_a_mode_318] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_53, Vars.UnsqueezeAxes1211, NumDims.x_encoder_a_model_53);
Vars.x_encoder_a_mode_318 = reshape(Vars.x_encoder_a_model_53, shape);

% Concat:
[Vars.x_encoder_a_mode_5, NumDims.x_encoder_a_mode_5] = onnxConcat(0, {Vars.x_encoder_a_mode_318, Vars.x_encoder_a_mode_69}, [NumDims.x_encoder_a_mode_318, NumDims.x_encoder_a_mode_69]);

% Unsqueeze:
[shape, NumDims.x_encoder_a_mode_319] = prepareUnsqueezeArgs(Vars.x_encoder_a_model_53, Vars.UnsqueezeAxes1212, NumDims.x_encoder_a_model_53);
Vars.x_encoder_a_mode_319 = reshape(Vars.x_encoder_a_model_53, shape);

% Concat:
[Vars.x_encoder_a_mode_6, NumDims.x_encoder_a_mode_6] = onnxConcat(0, {Vars.x_encoder_a_mode_319, Vars.x_encoder_a_mode_70}, [NumDims.x_encoder_a_mode_319, NumDims.x_encoder_a_mode_70]);

% Reshape:
[shape, NumDims.x_encoder_a_mode_200] = prepareReshapeArgs(Vars.x_encoder_a_model_87, Vars.x_encoder_a_mode_5, NumDims.x_encoder_a_model_87, 0);
Vars.x_encoder_a_mode_200 = reshape(Vars.x_encoder_a_model_87, shape{:});

% Reshape:
[shape, NumDims.x_encoder_a_mode_201] = prepareReshapeArgs(Vars.x_encoder_a_model_86, Vars.x_encoder_a_mode_6, NumDims.x_encoder_a_model_86, 0);
Vars.x_encoder_a_mode_201 = reshape(Vars.x_encoder_a_model_86, shape{:});

% Div:
Vars.x_encoder_a_obs_n_3 = Vars.x_encoder_a_Slice_ou ./ Vars.onnx__Div_970;
NumDims.x_encoder_a_obs_n_3 = max(NumDims.x_encoder_a_Slice_ou, NumDims.onnx__Div_970);

% Abs:
Vars.x_encoder_a_obs_nn1_ = abs(Vars.x_encoder_a_obs_n_3);
NumDims.x_encoder_a_obs_nn1_ = NumDims.x_encoder_a_obs_n_3;

% Add:
Vars.x_encoder_a_obs_n_1 = Vars.x_encoder_a_obs_nn1_ + Vars.x_encoder_a_obs_n_2;
NumDims.x_encoder_a_obs_n_1 = max(NumDims.x_encoder_a_obs_nn1_, NumDims.x_encoder_a_obs_n_2);

% Log:
Vars.x_encoder_a_obs_n_4 = log(Vars.x_encoder_a_obs_n_1);
NumDims.x_encoder_a_obs_n_4 = NumDims.x_encoder_a_obs_n_1;

% Sign:
Vars.x_encoder_a_obs_n_6 = sign(Vars.x_encoder_a_obs_n_3);
NumDims.x_encoder_a_obs_n_6 = NumDims.x_encoder_a_obs_n_3;

% Mul:
Vars.x_encoder_a_obs_n_5 = Vars.x_encoder_a_obs_n_4 .* Vars.x_encoder_a_obs_n_6;
NumDims.x_encoder_a_obs_n_5 = max(NumDims.x_encoder_a_obs_n_4, NumDims.x_encoder_a_obs_n_6);

% Clip:
Vars.x_encoder_a_obs_n_7 = min(Vars.x_encoder_a_obs_n_8, max(Vars.x_encoder_a_obs_n_9, Vars.x_encoder_a_obs_n_5));
NumDims.x_encoder_a_obs_n_7 = NumDims.x_encoder_a_obs_n_5;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_encoder_a_obs_n_10] = prepareGemmArgs(Vars.x_encoder_a_obs_n_7, Vars.alg_o_encoder_a_ob_2, Vars.alg_o_encoder_a_ob_1, Vars.Gemmalpha1213, Vars.Gemmbeta1214, 0, 1, NumDims.alg_o_encoder_a_ob_1);
Vars.x_encoder_a_obs_n_10 = alpha*B*A + beta*C;

% Concat:
[Vars.x_encoder_a_Concat_5, NumDims.x_encoder_a_Concat_5] = onnxConcat(1, {Vars.x_encoder_a_mode_162, Vars.x_encoder_a_obs_n_10}, [NumDims.x_encoder_a_mode_162, NumDims.x_encoder_a_obs_n_10]);

% Tanh:
Vars.x_encoder_a_Tanh_1_o = tanh(Vars.x_encoder_a_Concat_5);
NumDims.x_encoder_a_Tanh_1_o = NumDims.x_encoder_a_Concat_5;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_encoder_a_model_ou] = prepareGemmArgs(Vars.x_encoder_a_Tanh_1_o, Vars.alg_o_encoder_a_m_10, Vars.alg_o_encoder_a_m_9, Vars.Gemmalpha1215, Vars.Gemmbeta1216, 0, 1, NumDims.alg_o_encoder_a_m_9);
Vars.x_encoder_a_model_ou = alpha*B*A + beta*C;

% Tanh:
Vars.x_encoder_a_Tanh_2_o = tanh(Vars.x_encoder_a_model_ou);
NumDims.x_encoder_a_Tanh_2_o = NumDims.x_encoder_a_model_ou;

% Shape:
[Vars.x_Shape_output_0, NumDims.x_Shape_output_0] = onnxShape(Vars.x_encoder_a_Tanh_2_o, NumDims.x_encoder_a_Tanh_2_o);

% Gather:
[Vars.x_Gather_output_0, NumDims.x_Gather_output_0] = onnxGather(Vars.x_Shape_output_0, Vars.x_Constant_1_output_, 0, NumDims.x_Shape_output_0, NumDims.x_Constant_1_output_);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_output_0] = prepareUnsqueezeArgs(Vars.x_Gather_output_0, Vars.UnsqueezeAxes1217, NumDims.x_Gather_output_0);
Vars.x_Unsqueeze_output_0 = reshape(Vars.x_Gather_output_0, shape);

% Concat:
[Vars.x_Concat_output_0, NumDims.x_Concat_output_0] = onnxConcat(0, {Vars.x_Unsqueeze_output_0, Vars.x_Constant_2_output_}, [NumDims.x_Unsqueeze_output_0, NumDims.x_Constant_2_output_]);

% Reshape:
[shape, NumDims.x_Reshape_output_0] = prepareReshapeArgs(Vars.x_encoder_a_Tanh_2_o, Vars.x_Concat_output_0, NumDims.x_encoder_a_Tanh_2_o, 0);
Vars.x_Reshape_output_0 = reshape(Vars.x_encoder_a_Tanh_2_o, shape{:});

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_0_Gemm] = prepareGemmArgs(Vars.x_Reshape_output_0, Vars.alg_o_actor_model__1, Vars.alg_o_actor_model_0_, Vars.Gemmalpha1218, Vars.Gemmbeta1219, 0, 1, NumDims.alg_o_actor_model_0_);
Vars.x_model_model_0_Gemm = alpha*B*A + beta*C;

% Tanh:
Vars.x_model_model_1_Tanh = tanh(Vars.x_model_model_0_Gemm);
NumDims.x_model_model_1_Tanh = NumDims.x_model_model_0_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_model_model_2_Gemm] = prepareGemmArgs(Vars.x_model_model_1_Tanh, Vars.alg_o_actor_model__2, Vars.alg_o_actor_model_2_, Vars.Gemmalpha1220, Vars.Gemmbeta1221, 0, 1, NumDims.alg_o_actor_model_2_);
Vars.x_model_model_2_Gemm = alpha*B*A + beta*C;

% Tanh:
Vars.x_Tanh_output_0 = tanh(Vars.x_model_model_2_Gemm);
NumDims.x_Tanh_output_0 = NumDims.x_model_model_2_Gemm;

% Gemm:
[A, B, C, alpha, beta, NumDims.x_mean_layer_Gemm_ou] = prepareGemmArgs(Vars.x_Tanh_output_0, Vars.alg_o_actor_mean_l_1, Vars.alg_o_actor_mean_lay, Vars.Gemmalpha1222, Vars.Gemmbeta1223, 0, 1, NumDims.alg_o_actor_mean_lay);
Vars.x_mean_layer_Gemm_ou = alpha*B*A + beta*C;

% Shape:
[Vars.x_Shape_1_output_0, NumDims.x_Shape_1_output_0] = onnxShape(Vars.x_mean_layer_Gemm_ou, NumDims.x_mean_layer_Gemm_ou);

% Expand:
[shape, NumDims.x_Expand_output_0] = prepareExpandArgs(Vars.x_Shape_1_output_0);
Vars.x_Expand_output_0 = Vars.alg_o_actor_log_std + zeros(shape);

% Clip:
Vars.x_Clip_output_0 = min(Vars.x_Constant_4_output_, max(Vars.x_Constant_3_output_, Vars.x_Expand_output_0));
NumDims.x_Clip_output_0 = NumDims.x_Expand_output_0;

% Exp:
Vars.x_Exp_output_0 = exp(Vars.x_Clip_output_0);
NumDims.x_Exp_output_0 = NumDims.x_Clip_output_0;

% Tanh:
Vars.x_Tanh_1_output_0 = tanh(Vars.x_mean_layer_Gemm_ou);
NumDims.x_Tanh_1_output_0 = NumDims.x_mean_layer_Gemm_ou;

% Shape:
[Vars.x_Shape_2_output_0, NumDims.x_Shape_2_output_0] = onnxShape(Vars.x_Tanh_1_output_0, NumDims.x_Tanh_1_output_0);

% Gather:
[Vars.x_Gather_1_output_0, NumDims.x_Gather_1_output_0] = onnxGather(Vars.x_Shape_2_output_0, Vars.x_Constant_5_output_, 0, NumDims.x_Shape_2_output_0, NumDims.x_Constant_5_output_);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_1_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1224, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_1_output = reshape(Vars.x_Gather_1_output_0, shape);

% Concat:
[Vars.x_Concat_1_output_0, NumDims.x_Concat_1_output_0] = onnxConcat(0, {Vars.x_Constant_6_output_, Vars.x_Unsqueeze_1_output}, [NumDims.x_Constant_6_output_, NumDims.x_Unsqueeze_1_output]);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_2_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1225, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_2_output = reshape(Vars.x_Gather_1_output_0, shape);

% Concat:
[Vars.x_Concat_2_output_0, NumDims.x_Concat_2_output_0] = onnxConcat(0, {Vars.x_Constant_7_output_, Vars.x_Unsqueeze_2_output}, [NumDims.x_Constant_7_output_, NumDims.x_Unsqueeze_2_output]);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_3_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1226, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_3_output = reshape(Vars.x_Gather_1_output_0, shape);

% Concat:
[Vars.x_Concat_3_output_0, NumDims.x_Concat_3_output_0] = onnxConcat(0, {Vars.x_Constant_8_output_, Vars.x_Unsqueeze_3_output}, [NumDims.x_Constant_8_output_, NumDims.x_Unsqueeze_3_output]);

% Unsqueeze:
[shape, NumDims.x_Unsqueeze_4_output] = prepareUnsqueezeArgs(Vars.x_Gather_1_output_0, Vars.UnsqueezeAxes1227, NumDims.x_Gather_1_output_0);
Vars.x_Unsqueeze_4_output = reshape(Vars.x_Gather_1_output_0, shape);

% Concat:
[Vars.x_Concat_4_output_0, NumDims.x_Concat_4_output_0] = onnxConcat(0, {Vars.x_Constant_9_output_, Vars.x_Unsqueeze_4_output}, [NumDims.x_Constant_9_output_, NumDims.x_Unsqueeze_4_output]);

% Shape:
[Vars.x_Shape_3_output_0, NumDims.x_Shape_3_output_0] = onnxShape(Vars.x_Concat_1_output_0, NumDims.x_Concat_1_output_0);

% ConstantOfShape:
[Vars.x_ConstantOfShape_ou, NumDims.x_ConstantOfShape_ou] = onnxConstantOfShape(Vars.ConstantOfShapeValue1228, Vars.x_Shape_3_output_0);

% Expand:
[shape, NumDims.x_Expand_1_output_0] = prepareExpandArgs(Vars.x_ConstantOfShape_ou);
Vars.x_Expand_1_output_0 = Vars.onnx__Expand_740 + zeros(shape);

% Tile:
[sz, NumDims.x_Tile_output_0] = prepareTileArgs(Vars.x_Concat_2_output_0);
Vars.x_Tile_output_0 = repmat(Vars.x_Expand_1_output_0, sz);

% Cast:
Vars.x_Cast_output_0 = single(Vars.x_Tile_output_0);
NumDims.x_Cast_output_0 = NumDims.x_Tile_output_0;

% ConstantOfShape:
[Vars.x_ConstantOfShape_1_, NumDims.x_ConstantOfShape_1_] = onnxConstantOfShape(Vars.ConstantOfShapeValue1229, Vars.x_Concat_3_output_0);

% Cast:
Vars.x_Cast_1_output_0 = single(Vars.x_ConstantOfShape_1_);
NumDims.x_Cast_1_output_0 = NumDims.x_ConstantOfShape_1_;

% Concat:
[Vars.x_Concat_5_output_0, NumDims.x_Concat_5_output_0] = onnxConcat(0, {Vars.x_Cast_output_0, Vars.x_Cast_1_output_0}, [NumDims.x_Cast_output_0, NumDims.x_Cast_1_output_0]);

% Sub:
Vars.x_Sub_output_0 = Vars.x_Concat_5_output_0 - Vars.x_Tanh_1_output_0;
NumDims.x_Sub_output_0 = max(NumDims.x_Concat_5_output_0, NumDims.x_Tanh_1_output_0);

% Mul:
Vars.x_Mul_output_0 = Vars.x_Sub_output_0 .* Vars.x_Sub_output_0;
NumDims.x_Mul_output_0 = max(NumDims.x_Sub_output_0, NumDims.x_Sub_output_0);

% Neg:
Vars.x_Neg_output_0 = -(Vars.x_Mul_output_0);
NumDims.x_Neg_output_0 = NumDims.x_Mul_output_0;

% Mul:
Vars.x_Mul_1_output_0 = Vars.x_Exp_output_0 .* Vars.x_Exp_output_0;
NumDims.x_Mul_1_output_0 = max(NumDims.x_Exp_output_0, NumDims.x_Exp_output_0);

% Mul:
Vars.x_Mul_2_output_0 = Vars.x_Mul_1_output_0 .* Vars.x_Constant_10_output;
NumDims.x_Mul_2_output_0 = max(NumDims.x_Mul_1_output_0, NumDims.x_Constant_10_output);

% Div:
Vars.x_Div_output_0 = Vars.x_Neg_output_0 ./ Vars.x_Mul_2_output_0;
NumDims.x_Div_output_0 = max(NumDims.x_Neg_output_0, NumDims.x_Mul_2_output_0);

% Exp:
Vars.x_Exp_1_output_0 = exp(Vars.x_Div_output_0);
NumDims.x_Exp_1_output_0 = NumDims.x_Div_output_0;

% Cast:
Vars.x_Cast_2_output_0 = single(Vars.x_Exp_1_output_0);
NumDims.x_Cast_2_output_0 = NumDims.x_Exp_1_output_0;

% Slice:
[Indices, NumDims.x_Slice_output_0] = prepareSliceArgs(Vars.x_Cast_2_output_0, Vars.x_Constant_12_output, Vars.x_Constant_13_output, Vars.x_Constant_11_output, Vars.x_Constant_14_output, NumDims.x_Cast_2_output_0);
Vars.x_Slice_output_0 = subsref(Vars.x_Cast_2_output_0, Indices);

% Slice:
[Indices, NumDims.x_Slice_1_output_0] = prepareSliceArgs(Vars.x_Cast_2_output_0, Vars.x_Constant_16_output, Vars.x_Constant_17_output, Vars.x_Constant_15_output, Vars.x_Constant_18_output, NumDims.x_Cast_2_output_0);
Vars.x_Slice_1_output_0 = subsref(Vars.x_Cast_2_output_0, Indices);

% Add:
Vars.x_Add_output_0 = Vars.x_Slice_output_0 + Vars.x_Slice_1_output_0;
NumDims.x_Add_output_0 = max(NumDims.x_Slice_output_0, NumDims.x_Slice_1_output_0);

% ReduceSum:
dims = prepareReduceArgs(Vars.ReduceSumAxes1230, NumDims.x_Add_output_0);
Vars.x_ReduceSum_output_0 = sum(Vars.x_Add_output_0, dims);
[Vars.x_ReduceSum_output_0, NumDims.x_ReduceSum_output_0] = onnxSqueeze(Vars.x_ReduceSum_output_0, Vars.ReduceSumAxes1230, NumDims.x_Add_output_0);

% Div:
Vars.x_Div_1_output_0 = Vars.x_Add_output_0 ./ Vars.x_ReduceSum_output_0;
NumDims.x_Div_1_output_0 = max(NumDims.x_Add_output_0, NumDims.x_ReduceSum_output_0);

% Mul:
Vars.x_Mul_3_output_0 = Vars.x_Div_1_output_0 .* Vars.x_Constant_19_output;
NumDims.x_Mul_3_output_0 = max(NumDims.x_Div_1_output_0, NumDims.x_Constant_19_output);

% Add:
Vars.x_Add_1_output_0 = Vars.x_Mul_3_output_0 + Vars.x_Constant_20_output;
NumDims.x_Add_1_output_0 = max(NumDims.x_Mul_3_output_0, NumDims.x_Constant_20_output);

% CumSum:
[Vars.x_CumSum_output_0, NumDims.x_CumSum_output_0] = onnxCumSum(Vars.x_Add_1_output_0, Vars.x_Constant_21_output, 0, 0, NumDims.x_Add_1_output_0);

% ConstantOfShape:
[Vars.x_ConstantOfShape_2_, NumDims.x_ConstantOfShape_2_] = onnxConstantOfShape(Vars.ConstantOfShapeValue1231, Vars.x_Concat_4_output_0);

% Concat:
[Vars.x_Concat_6_output_0, NumDims.x_Concat_6_output_0] = onnxConcat(0, {Vars.x_ConstantOfShape_2_, Vars.x_CumSum_output_0}, [NumDims.x_ConstantOfShape_2_, NumDims.x_CumSum_output_0]);

% Div:
Vars.x_Div_2_output_0 = Vars.x_Split_output_1 ./ Vars.x_Constant_22_output;
NumDims.x_Div_2_output_0 = max(NumDims.x_Split_output_1, NumDims.x_Constant_22_output);

% Erf:
Vars.x_Erf_output_0 = erf(Vars.x_Div_2_output_0);
NumDims.x_Erf_output_0 = NumDims.x_Div_2_output_0;

% Add:
Vars.x_Add_2_output_0 = Vars.x_Erf_output_0 + Vars.x_Constant_23_output;
NumDims.x_Add_2_output_0 = max(NumDims.x_Erf_output_0, NumDims.x_Constant_23_output);

% Mul:
Vars.x_Mul_4_output_0 = Vars.x_Add_2_output_0 .* Vars.x_Constant_24_output;
NumDims.x_Mul_4_output_0 = max(NumDims.x_Add_2_output_0, NumDims.x_Constant_24_output);

% Clip:
Vars.x_Clip_1_output_0 = min(Vars.x_Constant_26_output, max(Vars.x_Constant_25_output, Vars.x_Mul_4_output_0));
NumDims.x_Clip_1_output_0 = NumDims.x_Mul_4_output_0;

% Sub:
Vars.x_Sub_1_output_0 = Vars.x_Clip_1_output_0 - Vars.x_Concat_6_output_0;
NumDims.x_Sub_1_output_0 = max(NumDims.x_Clip_1_output_0, NumDims.x_Concat_6_output_0);

% Sign:
Vars.x_Sign_output_0 = sign(Vars.x_Sub_1_output_0);
NumDims.x_Sign_output_0 = NumDims.x_Sub_1_output_0;

% Clip:
Vars.x_Clip_2_output_0 = min(Vars.x_Constant_28_output, max(Vars.x_Constant_27_output, Vars.x_Sign_output_0));
NumDims.x_Clip_2_output_0 = NumDims.x_Sign_output_0;

% ReduceSum:
dims = prepareReduceArgs(Vars.ReduceSumAxes1232, NumDims.x_Clip_2_output_0);
Vars.x_ReduceSum_1_output = sum(Vars.x_Clip_2_output_0, dims);
[Vars.x_ReduceSum_1_output, NumDims.x_ReduceSum_1_output] = onnxSqueeze(Vars.x_ReduceSum_1_output, Vars.ReduceSumAxes1232, NumDims.x_Clip_2_output_0);

% Clip:
Vars.x_Clip_3_output_0 = min(Vars.x_Constant_30_output, max(Vars.x_Constant_29_output, Vars.x_ReduceSum_1_output));
NumDims.x_Clip_3_output_0 = NumDims.x_ReduceSum_1_output;

% Cast:
Vars.x_Cast_3_output_0 = cast(int32(extractdata(Vars.x_Clip_3_output_0)), 'like', Vars.x_Clip_3_output_0);
NumDims.x_Cast_3_output_0 = NumDims.x_Clip_3_output_0;

% Sub:
Vars.x_Sub_2_output_0 = Vars.x_Cast_3_output_0 - Vars.x_Constant_31_output;
NumDims.x_Sub_2_output_0 = max(NumDims.x_Cast_3_output_0, NumDims.x_Constant_31_output);

% Cast:
Vars.x_Cast_4_output_0 = cast(int64(extractdata(Vars.x_Gather_1_output_0)), 'like', Vars.x_Gather_1_output_0);
NumDims.x_Cast_4_output_0 = NumDims.x_Gather_1_output_0;

% Range:
Vars.x_Range_output_0 = dlarray(Vars.x_Constant_32_output:Vars.x_Constant_33_output:Vars.x_Cast_4_output_0-sign(Vars.x_Constant_33_output))';
NumDims.x_Range_output_0 = 1;

% Cast:
Vars.x_Cast_5_output_0 = cast(int64(extractdata(Vars.x_Range_output_0)), 'like', Vars.x_Range_output_0);
NumDims.x_Cast_5_output_0 = NumDims.x_Range_output_0;

% Shape:
[Vars.x_Shape_4_output_0, NumDims.x_Shape_4_output_0] = onnxShape(Vars.x_Concat_6_output_0, NumDims.x_Concat_6_output_0);

% Gather:
[Vars.x_Gather_2_output_0, NumDims.x_Gather_2_output_0] = onnxGather(Vars.x_Shape_4_output_0, Vars.x_Constant_34_output, 0, NumDims.x_Shape_4_output_0, NumDims.x_Constant_34_output);

% Flatten:
[dim1, dim2, NumDims.x_Flatten_output_0] = prepareFlattenArgs(Vars.x_Concat_6_output_0, 2, NumDims.x_Concat_6_output_0);
Vars.x_Flatten_output_0 = reshape(Vars.x_Concat_6_output_0, dim1, dim2);

% Cast:
Vars.x_Cast_6_output_0 = cast(int64(extractdata(Vars.x_Sub_2_output_0)), 'like', Vars.x_Sub_2_output_0);
NumDims.x_Cast_6_output_0 = NumDims.x_Sub_2_output_0;

% Mul:
Vars.x_Mul_5_output_0 = Vars.x_Cast_6_output_0 .* Vars.x_Gather_2_output_0;
NumDims.x_Mul_5_output_0 = max(NumDims.x_Cast_6_output_0, NumDims.x_Gather_2_output_0);

% Add:
Vars.x_Add_3_output_0 = Vars.x_Cast_5_output_0 + Vars.x_Mul_5_output_0;
NumDims.x_Add_3_output_0 = max(NumDims.x_Cast_5_output_0, NumDims.x_Mul_5_output_0);

% Gather:
[Vars.x_Gather_3_output_0, NumDims.x_Gather_3_output_0] = onnxGather(Vars.x_Flatten_output_0, Vars.x_Add_3_output_0, 0, NumDims.x_Flatten_output_0, NumDims.x_Add_3_output_0);

% Shape:
[Vars.x_Shape_5_output_0, NumDims.x_Shape_5_output_0] = onnxShape(Vars.x_Add_3_output_0, NumDims.x_Add_3_output_0);

% Reshape:
[shape, NumDims.x_Reshape_1_output_0] = prepareReshapeArgs(Vars.x_Gather_3_output_0, Vars.x_Constant_35_output, NumDims.x_Gather_3_output_0, 0);
Vars.x_Reshape_1_output_0 = reshape(Vars.x_Gather_3_output_0, shape{:});

% Concat:
[Vars.x_Concat_7_output_0, NumDims.x_Concat_7_output_0] = onnxConcat(0, {Vars.x_Shape_5_output_0}, [NumDims.x_Shape_5_output_0]);

% Reshape:
[shape, NumDims.x_Reshape_2_output_0] = prepareReshapeArgs(Vars.x_Reshape_1_output_0, Vars.x_Concat_7_output_0, NumDims.x_Reshape_1_output_0, 0);
Vars.x_Reshape_2_output_0 = reshape(Vars.x_Reshape_1_output_0, shape{:});

% Sub:
Vars.x_Sub_3_output_0 = Vars.x_Clip_1_output_0 - Vars.x_Reshape_2_output_0;
NumDims.x_Sub_3_output_0 = max(NumDims.x_Clip_1_output_0, NumDims.x_Reshape_2_output_0);

% Shape:
[Vars.x_Shape_6_output_0, NumDims.x_Shape_6_output_0] = onnxShape(Vars.x_Concat_6_output_0, NumDims.x_Concat_6_output_0);

% Gather:
[Vars.x_Gather_4_output_0, NumDims.x_Gather_4_output_0] = onnxGather(Vars.x_Shape_6_output_0, Vars.x_Constant_36_output, 0, NumDims.x_Shape_6_output_0, NumDims.x_Constant_36_output);

% Flatten:
[dim1, dim2, NumDims.x_Flatten_1_output_0] = prepareFlattenArgs(Vars.x_Concat_6_output_0, 2, NumDims.x_Concat_6_output_0);
Vars.x_Flatten_1_output_0 = reshape(Vars.x_Concat_6_output_0, dim1, dim2);

% Cast:
Vars.x_Cast_7_output_0 = cast(int64(extractdata(Vars.x_Cast_3_output_0)), 'like', Vars.x_Cast_3_output_0);
NumDims.x_Cast_7_output_0 = NumDims.x_Cast_3_output_0;

% Mul:
Vars.x_Mul_6_output_0 = Vars.x_Cast_7_output_0 .* Vars.x_Gather_4_output_0;
NumDims.x_Mul_6_output_0 = max(NumDims.x_Cast_7_output_0, NumDims.x_Gather_4_output_0);

% Add:
Vars.x_Add_4_output_0 = Vars.x_Cast_5_output_0 + Vars.x_Mul_6_output_0;
NumDims.x_Add_4_output_0 = max(NumDims.x_Cast_5_output_0, NumDims.x_Mul_6_output_0);

% Gather:
[Vars.x_Gather_5_output_0, NumDims.x_Gather_5_output_0] = onnxGather(Vars.x_Flatten_1_output_0, Vars.x_Add_4_output_0, 0, NumDims.x_Flatten_1_output_0, NumDims.x_Add_4_output_0);

% Shape:
[Vars.x_Shape_7_output_0, NumDims.x_Shape_7_output_0] = onnxShape(Vars.x_Add_4_output_0, NumDims.x_Add_4_output_0);

% Reshape:
[shape, NumDims.x_Reshape_3_output_0] = prepareReshapeArgs(Vars.x_Gather_5_output_0, Vars.x_Constant_37_output, NumDims.x_Gather_5_output_0, 0);
Vars.x_Reshape_3_output_0 = reshape(Vars.x_Gather_5_output_0, shape{:});

% Concat:
[Vars.x_Concat_8_output_0, NumDims.x_Concat_8_output_0] = onnxConcat(0, {Vars.x_Shape_7_output_0}, [NumDims.x_Shape_7_output_0]);

% Reshape:
[shape, NumDims.x_Reshape_4_output_0] = prepareReshapeArgs(Vars.x_Reshape_3_output_0, Vars.x_Concat_8_output_0, NumDims.x_Reshape_3_output_0, 0);
Vars.x_Reshape_4_output_0 = reshape(Vars.x_Reshape_3_output_0, shape{:});

% Sub:
Vars.x_Sub_4_output_0 = Vars.x_Reshape_4_output_0 - Vars.x_Clip_1_output_0;
NumDims.x_Sub_4_output_0 = max(NumDims.x_Reshape_4_output_0, NumDims.x_Clip_1_output_0);

% Abs:
Vars.x_Abs_output_0 = abs(Vars.x_Sub_4_output_0);
NumDims.x_Abs_output_0 = NumDims.x_Sub_4_output_0;

% Add:
Vars.x_Add_5_output_0 = Vars.x_Abs_output_0 + Vars.x_Constant_38_output;
NumDims.x_Add_5_output_0 = max(NumDims.x_Abs_output_0, NumDims.x_Constant_38_output);

% Abs:
Vars.x_Abs_1_output_0 = abs(Vars.x_Sub_3_output_0);
NumDims.x_Abs_1_output_0 = NumDims.x_Sub_3_output_0;

% Add:
Vars.x_Add_6_output_0 = Vars.x_Abs_1_output_0 + Vars.x_Abs_output_0;
NumDims.x_Add_6_output_0 = max(NumDims.x_Abs_1_output_0, NumDims.x_Abs_output_0);

% Add:
Vars.x_Add_7_output_0 = Vars.x_Add_6_output_0 + Vars.x_Constant_39_output;
NumDims.x_Add_7_output_0 = max(NumDims.x_Add_6_output_0, NumDims.x_Constant_39_output);

% Div:
Vars.x_Div_3_output_0 = Vars.x_Add_5_output_0 ./ Vars.x_Add_7_output_0;
NumDims.x_Div_3_output_0 = max(NumDims.x_Add_5_output_0, NumDims.x_Add_7_output_0);

% Sub:
Vars.x_Sub_5_output_0 = Vars.x_Constant_40_output - Vars.x_Div_3_output_0;
NumDims.x_Sub_5_output_0 = max(NumDims.x_Constant_40_output, NumDims.x_Div_3_output_0);

% Shape:
[Vars.x_Shape_8_output_0, NumDims.x_Shape_8_output_0] = onnxShape(Vars.x_Concat_5_output_0, NumDims.x_Concat_5_output_0);

% Gather:
[Vars.x_Gather_6_output_0, NumDims.x_Gather_6_output_0] = onnxGather(Vars.x_Shape_8_output_0, Vars.x_Constant_41_output, 0, NumDims.x_Shape_8_output_0, NumDims.x_Constant_41_output);

% Flatten:
[dim1, dim2, NumDims.x_Flatten_2_output_0] = prepareFlattenArgs(Vars.x_Concat_5_output_0, 2, NumDims.x_Concat_5_output_0);
Vars.x_Flatten_2_output_0 = reshape(Vars.x_Concat_5_output_0, dim1, dim2);

% Cast:
Vars.x_Cast_8_output_0 = cast(int64(extractdata(Vars.x_Sub_2_output_0)), 'like', Vars.x_Sub_2_output_0);
NumDims.x_Cast_8_output_0 = NumDims.x_Sub_2_output_0;

% Mul:
Vars.x_Mul_7_output_0 = Vars.x_Cast_8_output_0 .* Vars.x_Gather_6_output_0;
NumDims.x_Mul_7_output_0 = max(NumDims.x_Cast_8_output_0, NumDims.x_Gather_6_output_0);

% Add:
Vars.x_Add_8_output_0 = Vars.x_Cast_5_output_0 + Vars.x_Mul_7_output_0;
NumDims.x_Add_8_output_0 = max(NumDims.x_Cast_5_output_0, NumDims.x_Mul_7_output_0);

% Gather:
[Vars.x_Gather_7_output_0, NumDims.x_Gather_7_output_0] = onnxGather(Vars.x_Flatten_2_output_0, Vars.x_Add_8_output_0, 0, NumDims.x_Flatten_2_output_0, NumDims.x_Add_8_output_0);

% Shape:
[Vars.x_Shape_9_output_0, NumDims.x_Shape_9_output_0] = onnxShape(Vars.x_Add_8_output_0, NumDims.x_Add_8_output_0);

% Reshape:
[shape, NumDims.x_Reshape_5_output_0] = prepareReshapeArgs(Vars.x_Gather_7_output_0, Vars.x_Constant_42_output, NumDims.x_Gather_7_output_0, 0);
Vars.x_Reshape_5_output_0 = reshape(Vars.x_Gather_7_output_0, shape{:});

% Concat:
[Vars.x_Concat_9_output_0, NumDims.x_Concat_9_output_0] = onnxConcat(0, {Vars.x_Shape_9_output_0}, [NumDims.x_Shape_9_output_0]);

% Reshape:
[shape, NumDims.x_Reshape_6_output_0] = prepareReshapeArgs(Vars.x_Reshape_5_output_0, Vars.x_Concat_9_output_0, NumDims.x_Reshape_5_output_0, 0);
Vars.x_Reshape_6_output_0 = reshape(Vars.x_Reshape_5_output_0, shape{:});

% Shape:
[Vars.x_Shape_10_output_0, NumDims.x_Shape_10_output_0] = onnxShape(Vars.x_Concat_5_output_0, NumDims.x_Concat_5_output_0);

% Gather:
[Vars.x_Gather_8_output_0, NumDims.x_Gather_8_output_0] = onnxGather(Vars.x_Shape_10_output_0, Vars.x_Constant_43_output, 0, NumDims.x_Shape_10_output_0, NumDims.x_Constant_43_output);

% Flatten:
[dim1, dim2, NumDims.x_Flatten_3_output_0] = prepareFlattenArgs(Vars.x_Concat_5_output_0, 2, NumDims.x_Concat_5_output_0);
Vars.x_Flatten_3_output_0 = reshape(Vars.x_Concat_5_output_0, dim1, dim2);

% Cast:
Vars.x_Cast_9_output_0 = cast(int64(extractdata(Vars.x_Cast_3_output_0)), 'like', Vars.x_Cast_3_output_0);
NumDims.x_Cast_9_output_0 = NumDims.x_Cast_3_output_0;

% Mul:
Vars.x_Mul_8_output_0 = Vars.x_Cast_9_output_0 .* Vars.x_Gather_8_output_0;
NumDims.x_Mul_8_output_0 = max(NumDims.x_Cast_9_output_0, NumDims.x_Gather_8_output_0);

% Add:
Vars.x_Add_9_output_0 = Vars.x_Cast_5_output_0 + Vars.x_Mul_8_output_0;
NumDims.x_Add_9_output_0 = max(NumDims.x_Cast_5_output_0, NumDims.x_Mul_8_output_0);

% Gather:
[Vars.x_Gather_9_output_0, NumDims.x_Gather_9_output_0] = onnxGather(Vars.x_Flatten_3_output_0, Vars.x_Add_9_output_0, 0, NumDims.x_Flatten_3_output_0, NumDims.x_Add_9_output_0);

% Shape:
[Vars.x_Shape_11_output_0, NumDims.x_Shape_11_output_0] = onnxShape(Vars.x_Add_9_output_0, NumDims.x_Add_9_output_0);

% Reshape:
[shape, NumDims.x_Reshape_7_output_0] = prepareReshapeArgs(Vars.x_Gather_9_output_0, Vars.x_Constant_44_output, NumDims.x_Gather_9_output_0, 0);
Vars.x_Reshape_7_output_0 = reshape(Vars.x_Gather_9_output_0, shape{:});

% Concat:
[Vars.x_Concat_10_output_0, NumDims.x_Concat_10_output_0] = onnxConcat(0, {Vars.x_Shape_11_output_0}, [NumDims.x_Shape_11_output_0]);

% Reshape:
[shape, NumDims.x_Reshape_8_output_0] = prepareReshapeArgs(Vars.x_Reshape_7_output_0, Vars.x_Concat_10_output_0, NumDims.x_Reshape_7_output_0, 0);
Vars.x_Reshape_8_output_0 = reshape(Vars.x_Reshape_7_output_0, shape{:});

% Mul:
Vars.x_Mul_9_output_0 = Vars.x_Reshape_6_output_0 .* Vars.x_Div_3_output_0;
NumDims.x_Mul_9_output_0 = max(NumDims.x_Reshape_6_output_0, NumDims.x_Div_3_output_0);

% Mul:
Vars.x_Mul_10_output_0 = Vars.x_Reshape_8_output_0 .* Vars.x_Sub_5_output_0;
NumDims.x_Mul_10_output_0 = max(NumDims.x_Reshape_8_output_0, NumDims.x_Sub_5_output_0);

% Add:
Vars.x_Add_10_output_0 = Vars.x_Mul_9_output_0 + Vars.x_Mul_10_output_0;
NumDims.x_Add_10_output_0 = max(NumDims.x_Mul_9_output_0, NumDims.x_Mul_10_output_0);

% Add:
Vars.x_Add_11_output_0 = Vars.x_Add_10_output_0 + Vars.x_Constant_45_output;
NumDims.x_Add_11_output_0 = max(NumDims.x_Add_10_output_0, NumDims.x_Constant_45_output);

% Mul:
Vars.x_Mul_11_output_0 = Vars.x_Add_11_output_0 .* Vars.x_Constant_46_output;
NumDims.x_Mul_11_output_0 = max(NumDims.x_Add_11_output_0, NumDims.x_Constant_46_output);

% Mul:
Vars.x_Mul_12_output_0 = Vars.x_Mul_11_output_0 .* Vars.x_Constant_47_output;
NumDims.x_Mul_12_output_0 = max(NumDims.x_Mul_11_output_0, NumDims.x_Constant_47_output);

% Add:
Vars.x_Add_12_output_0 = Vars.x_Mul_12_output_0 + Vars.x_Constant_48_output;
NumDims.x_Add_12_output_0 = max(NumDims.x_Mul_12_output_0, NumDims.x_Constant_48_output);

% Shape:
[Vars.x_Shape_12_output_0, NumDims.x_Shape_12_output_0] = onnxShape(Vars.x_Add_12_output_0, NumDims.x_Add_12_output_0);

% Gather:
[Vars.x_Gather_10_output_0, NumDims.x_Gather_10_output_0] = onnxGather(Vars.x_Shape_12_output_0, Vars.x_Constant_49_output, 0, NumDims.x_Shape_12_output_0, NumDims.x_Constant_49_output);

% Equal:
Vars.x_Equal_output_0 = Vars.x_Gather_10_output_0 == Vars.x_Constant_50_output;
NumDims.x_Equal_output_0 = max(NumDims.x_Gather_10_output_0, NumDims.x_Constant_50_output);

% If:
[Vars.x_If_output_0, NumDims.x_If_output_0, state] = onnxIf(Vars.x_Equal_output_0, @IfThenGraph1233, @IfElseGraph1234, 1, Vars, NumDims, Training, state);
Vars = appendStructs(Vars, state);
% Shape:
[Vars.x_Shape_13_output_0, NumDims.x_Shape_13_output_0] = onnxShape(Vars.x_encoder_a_mode_200, NumDims.x_encoder_a_mode_200);

% Gather:
[Vars.x_Gather_11_output_0, NumDims.x_Gather_11_output_0] = onnxGather(Vars.x_Shape_13_output_0, Vars.x_Constant_51_output, 0, NumDims.x_Shape_13_output_0, NumDims.x_Constant_51_output);

% Equal:
Vars.x_Equal_1_output_0 = Vars.x_Gather_11_output_0 == Vars.x_Constant_52_output;
NumDims.x_Equal_1_output_0 = max(NumDims.x_Gather_11_output_0, NumDims.x_Constant_52_output);

% If:
[Vars.x_If_1_output_0, NumDims.x_If_1_output_0, state] = onnxIf(Vars.x_Equal_1_output_0, @IfThenGraph1238, @IfElseGraph1239, 1, Vars, NumDims, Training, state);
Vars = appendStructs(Vars, state);
% Shape:
[Vars.x_Shape_14_output_0, NumDims.x_Shape_14_output_0] = onnxShape(Vars.x_encoder_a_mode_201, NumDims.x_encoder_a_mode_201);

% Gather:
[Vars.x_Gather_12_output_0, NumDims.x_Gather_12_output_0] = onnxGather(Vars.x_Shape_14_output_0, Vars.x_Constant_53_output, 0, NumDims.x_Shape_14_output_0, NumDims.x_Constant_53_output);

% Equal:
Vars.x_Equal_2_output_0 = Vars.x_Gather_12_output_0 == Vars.x_Constant_54_output;
NumDims.x_Equal_2_output_0 = max(NumDims.x_Gather_12_output_0, NumDims.x_Constant_54_output);

% If:
[Vars.x_If_2_output_0, NumDims.x_If_2_output_0, state] = onnxIf(Vars.x_Equal_2_output_0, @IfThenGraph1243, @IfElseGraph1244, 1, Vars, NumDims, Training, state);
Vars = appendStructs(Vars, state);
% Concat:
[Vars.output1, NumDims.output1] = onnxConcat(0, {Vars.x_If_output_0, Vars.x_If_1_output_0, Vars.x_If_2_output_0}, [NumDims.x_If_output_0, NumDims.x_If_1_output_0, NumDims.x_If_2_output_0]);

% Set graph output arguments from Vars and NumDims:
output1 = Vars.output1;
output1NumDims1249 = NumDims.output1;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Squeeze_output_0, x_Squeeze_output_0NumDims1236, state] = IfThenGraph1233(Vars, NumDims, Training, state)
% Function implementing the graph 'IfThenGraph1233'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Squeeze:
[Vars.x_Squeeze_output_0, NumDims.x_Squeeze_output_0] = onnxSqueeze(Vars.x_Add_12_output_0, Vars.SqueezeAxes1235, NumDims.x_Add_12_output_0);

% Set graph output arguments from Vars and NumDims:
x_Squeeze_output_0 = Vars.x_Squeeze_output_0;
x_Squeeze_output_0NumDims1236 = NumDims.x_Squeeze_output_0;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Identity_output_0, x_Identity_output_0NumDims1237, state] = IfElseGraph1234(Vars, NumDims, Training, state)
% Function implementing the graph 'IfElseGraph1234'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Identity:
Vars.x_Identity_output_0 = Vars.x_Add_12_output_0;
NumDims.x_Identity_output_0 = NumDims.x_Add_12_output_0;

% Set graph output arguments from Vars and NumDims:
x_Identity_output_0 = Vars.x_Identity_output_0;
x_Identity_output_0NumDims1237 = NumDims.x_Identity_output_0;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Squeeze_1_output_0, x_Squeeze_1_output_0NumDims1241, state] = IfThenGraph1238(Vars, NumDims, Training, state)
% Function implementing the graph 'IfThenGraph1238'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Squeeze:
[Vars.x_Squeeze_1_output_0, NumDims.x_Squeeze_1_output_0] = onnxSqueeze(Vars.x_encoder_a_mode_200, Vars.SqueezeAxes1240, NumDims.x_encoder_a_mode_200);

% Set graph output arguments from Vars and NumDims:
x_Squeeze_1_output_0 = Vars.x_Squeeze_1_output_0;
x_Squeeze_1_output_0NumDims1241 = NumDims.x_Squeeze_1_output_0;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Identity_1_output_, x_Identity_1_output_NumDims1242, state] = IfElseGraph1239(Vars, NumDims, Training, state)
% Function implementing the graph 'IfElseGraph1239'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Identity:
Vars.x_Identity_1_output_ = Vars.x_encoder_a_mode_200;
NumDims.x_Identity_1_output_ = NumDims.x_encoder_a_mode_200;

% Set graph output arguments from Vars and NumDims:
x_Identity_1_output_ = Vars.x_Identity_1_output_;
x_Identity_1_output_NumDims1242 = NumDims.x_Identity_1_output_;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Squeeze_2_output_0, x_Squeeze_2_output_0NumDims1246, state] = IfThenGraph1243(Vars, NumDims, Training, state)
% Function implementing the graph 'IfThenGraph1243'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Squeeze:
[Vars.x_Squeeze_2_output_0, NumDims.x_Squeeze_2_output_0] = onnxSqueeze(Vars.x_encoder_a_mode_201, Vars.SqueezeAxes1245, NumDims.x_encoder_a_mode_201);

% Set graph output arguments from Vars and NumDims:
x_Squeeze_2_output_0 = Vars.x_Squeeze_2_output_0;
x_Squeeze_2_output_0NumDims1246 = NumDims.x_Squeeze_2_output_0;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [x_Identity_2_output_, x_Identity_2_output_NumDims1247, state] = IfElseGraph1244(Vars, NumDims, Training, state)
% Function implementing the graph 'IfElseGraph1244'
% Update Vars and NumDims from the graph's formal input parameters. Note that state variables are already in Vars.

% Execute the operators:
% Identity:
Vars.x_Identity_2_output_ = Vars.x_encoder_a_mode_201;
NumDims.x_Identity_2_output_ = NumDims.x_encoder_a_mode_201;

% Set graph output arguments from Vars and NumDims:
x_Identity_2_output_ = Vars.x_Identity_2_output_;
x_Identity_2_output_NumDims1247 = NumDims.x_Identity_2_output_;
% Set output state from Vars:
state = updateStruct(state, Vars);
end

function [inputDataPerms, outputDataPerms, Training] = parseInputs(input, numDataOutputs, params, varargin)
% Function to validate inputs to Split_To_ConcatFcn:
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

function [output1] = postprocessOutput(output1, outputDataPerms, anyDlarrayInputs, Training, varargin)
% Set output type:
if ~anyDlarrayInputs && ~Training
if isdlarray(output1)
output1 = extractdata(output1);
end
end
% Permute outputs if requested:
output1 = permuteOutputVar(output1, outputDataPerms{1}, 1);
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

function [Y, numDimsX] = onnxCumSum(X, ONNXAxis, exclusive, reverse, numDimsX)
% Implements the ONNX CumSum operator. It needs to work on dlarrays and be
% differentiable. dlarray has no cumsum method. To achieve
% differentiability, this implementation performs the cumsum in a loop of
% dlarray "+" operations.
Y = zeros(size(X), 'like', X);
% ONNXaxis is origin 0.
if ONNXAxis<0
    ONNXAxis = ONNXAxis + numDimsX;
end
DLTAxis = numDimsX - ONNXAxis;
D = size(X, DLTAxis);
if reverse
    % Set the Dth element:
    sD = iMakeSubs(D, DLTAxis, numDimsX);
    Y = subsasgn(Y,sD, subsref(X,sD));                          % Y(:,:,D,:,:) = X(:,:,D,:,:)
    % Compute the cumsum downward from D-1 to 1
    for i = D-1:-1:1
        s = iMakeSubs(i, DLTAxis, numDimsX);
        sPrev = iMakeSubs(i+1, DLTAxis, numDimsX);
        Y = subsasgn(Y,s, subsref(Y,sPrev) + subsref(X,s));     % Y(:,:,i,:,:) = Y(:,:,i+1,:,:) + X(:,:,i,:,:)
    end
    % Shift down if exclusive
    if exclusive
        sTo = iMakeSubs(1:D-1, DLTAxis, numDimsX);
        sFrom = iMakeSubs(2:D, DLTAxis, numDimsX);
        Y = subsasgn(Y,sTo, subsref(Y,sFrom));                  % Y(:,:,1:D-1,:,:) = Y(:,:,2:D,:,:)
        Y = subsasgn(Y,sD, 0);                                  % Y(:,:,D,:,:) = 0
    end
else  % not reverse
    % Set the 1st element
    s1 = iMakeSubs(1, DLTAxis, numDimsX);
    Y = subsasgn(Y,s1, subsref(X,s1));                          % Y(:,:,1,:,:) = X(:,:,1,:,:)
    % Compute the cumsum upward from 2 to D
    for i = 2:D
        s = iMakeSubs(i, DLTAxis, numDimsX);
        sPrev = iMakeSubs(i-1, DLTAxis, numDimsX);
        Y = subsasgn(Y,s, subsref(Y,sPrev) + subsref(X,s));     % Y(:,:,i,:,:) = Y(:,:,i-1,:,:) + X(:,:,i,:,:)
    end
    % Shift up if exclusive
    if exclusive
        sFrom = iMakeSubs(1:D-1, DLTAxis, numDimsX);
        sTo = iMakeSubs(2:D, DLTAxis, numDimsX);
        Y = subsasgn(Y,sTo, subsref(Y,sFrom));                  % Y(:,:,2:D,:,:) = Y(:,:,1:D-1,:,:)
        Y = subsasgn(Y,s1, 0);                                  % Y(:,:,1,:,:) = 0
    end
end

    function s = iMakeSubs(i, DLTAxis, numDims)
        % Make a subsref struct to index (:,:,i,:,:), where the i is
        % placed on axis DLTAxis. i can be a single integer of a range
        % like 1:N or 1:2:N
        C = repmat({':'}, 1, numDims);
        C{DLTAxis} = i;
        s = substruct('()',C);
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

function varargout = onnxIf(cond, thenGraphFcn, elseGraphFcn, numOutputVars, Vars, NumDims, Training, state)
% Implements the ONNX If operator

% cond is a logical scalar. thenGraphFcn and elseGraphFcn are function
% handles. state is updated by the subgraphs. The subgraph output is a cell array
% of graph outputs, possibly empty if the graph produced no outputs,
% followed by state.
varargout = cell(1, numOutputVars*2 + 1);
if cond
    [varargout{:}] = thenGraphFcn(Vars, NumDims, Training, state);
else
    [varargout{:}] = elseGraphFcn(Vars, NumDims, Training, state);
end
% varargout is {graphOutput1, ..., graphOutputK, graphOutputNDims1,...graphOutputNDimsk, state}

end

function [D, numDimsD] = onnxMatMul(A, B, numDimsA, numDimsB)
% Implements the ONNX MatMul operator.

% If B is 1-D, temporarily extend it to a row vector
if numDimsB==1
    B = B(:)';
end
maxNumDims = max(numDimsA, numDimsB);
numDimsD = maxNumDims;
if maxNumDims > 2
    % Removes dlarray formats if only one of the input dlarrays is formatted.
    if sum([isempty(dims(A)), isempty(dims(B))]) == 1
        D = pagemtimes(stripdims(B), stripdims(A));
    else
    %computes matrix product of corresponding pages of input arrays A and
    %B.
    D = pagemtimes(B, A);
    end
else
    D = B * A;
    if numDimsA==1 || numDimsB==1
        D = D(:);
        numDimsD = 1;
    end
end
end

function [dlY, numDimsY] = onnxScatterND(dlX, dlI, dlU, numDimsX, numDimsI, numDimsU)
% Function implementing the ONNX ScatterND operator
dlX = stripdims(dlX);
dlI = stripdims(dlI);
dlU = stripdims(dlU);
dlY = dlX;
numDimsY = numDimsX;
r = numDimsX;
q = numDimsI;
assert(r>=1 && q>=1)
k = size(dlI, 1);   % In ONNX, shape of I is [<tupleHolderShape>, k], so k is first in reverse-ONNX.
assert(k>0 && k<=r)
expectedURank = q + r - k - 1;
assert(numDimsU==expectedURank)
% Convert the indices stored in dlI from origin-0 to origin-1
dlI = dlI + 1;
if r==1
    % k==1. This is simple 1D assignment no matter the size of dlI and dlU
    dlY(dlI(:)) = dlU(:);
elseif k==r
    % dlI size is [r, <tupleHolderShape>]. dlU size is
    % [<tupleHolderShape>]. Flip the first dimension of dlI to convert the
    % onnx indices to reverse-onnx indices. Flatten out tupleHolderShape in
    % dlI and dlU.
    dlI = flip(dlI,1);
    dlI = reshape(dlI, k, []);    % [k N]
    dlU = dlU(:)';                % [1 N]
    % Compute linear indices and do assignment
    for i = k:-1:1
        ICell{i} = dlI(i,:)';
    end
    linIdx = sub2ind(size(dlX), ICell{:});
    dlY(linIdx) = dlU;
else
    % dlI size is [k, <tupleHolderShape>]. dlU size is [r-k,
    % <tupleHolderShape>]. Flip the first dimension of dlI to convert the
    % onnx indices to reverse-onnx indices Loop over flattened
    % tupleHolderShape and do assignments. In ONNX, each assignment sets
    % the trailing r-k dimensions of Y. In MATLAB, we set the leading r-k
    % dimensions.
    dlI = flip(dlI,1);
    dlI = reshape(dlI, k, []);              % shape is [k N]
    uCell = num2cell(size(dlX, 1:r-k));     % value is {d1 ... d_(r-k)}
    dlU = reshape(dlU, uCell{:}, []);       % shape is [d1 ... d_(r-k) N]
    % Compute linear indices and do assignment
    for i = k:-1:1
        ICell{i} = dlI(i,:)';
    end
    trailingSizeX = size(dlX, r-k+1:r);                                             % The last k dims of dlX.
    if numel(trailingSizeX)<2
        trailingSizeX = [trailingSizeX, ones(1,2-numel(trailingSizeX))];
    end
    subspaceLinIdx = sub2ind(trailingSizeX, ICell{:});                              % Linear indices as if they indexed only the last k dims.
    numelLeadingData = prod(size(dlX, 1:r-k));                                      % Total number of elements in the first r-k dimensions of dlX.
    linIdxMat = (subspaceLinIdx(:)-1)'*numelLeadingData + (1:numelLeadingData)';    % Adding a row to a column to get a matrix!
    linIdx = linIdxMat(:);
    dlY(linIdx) = dlU;
end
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

function varargout = onnxSplit(X, ONNXaxis, splits, numSplits, numDimsX)
% Implements the ONNX Split operator

% ONNXaxis is origin 0. splits is a vector of the lengths of each segment.
% If numSplits is nonzero, instead split into segments of equal length.
if ONNXaxis<0
    ONNXaxis = ONNXaxis + numDimsX;
end
DLTAxis = numDimsX - ONNXaxis;
if numSplits > 0
    C       = size(X, DLTAxis);
    sz      = floor(C/numSplits);
    splits	= repmat(sz, 1, numSplits);
else
    splits = extractdata(splits);
end
S      = struct;
S.type = '()';
S.subs = repmat({':'}, 1, ndims(X));
splitIndices = [0 cumsum(splits(:)')];
numY = numel(splitIndices)-1;
for i = 1:numY
    from            = splitIndices(i) + 1;
    to              = splitIndices(i+1);
    S.subs{DLTAxis}	= from:to;
    % The first numY outputs are the Y's. The second numY outputs are their
    % numDims. We assume all the outputs of Split have the same numDims as
    % the input.
    varargout{i}        = subsref(X, S);
    varargout{i + numY} = numDimsX;  
end
end

function [Y, numDimsY] = onnxSqueeze(X, ONNXAxes, numDimsX)
% Implements the ONNX Squeeze operator
if numDimsX == 0
    Y = X;
    numDimsY = numDimsX;
else
    % Find the new ONNX shape
    curOShape = size(X, numDimsX:-1:1);
    if isempty(ONNXAxes)
        newOShape = curOShape(curOShape ~= 1);
    else
        ONNXAxes(ONNXAxes<0) = ONNXAxes(ONNXAxes<0) + numDimsX;
        newOShape = curOShape;
        newOShape(ONNXAxes+1) = [];
    end
    % Get numDimsY from ONNX shape
    numDimsY  = numel(newOShape);
    newMShape = [fliplr(newOShape) ones(1, 2-numDimsY)];    % Append 1's to shape if numDims<2
    Y         = reshape(X, newMShape);
end
end

function [output, numDimsOutput] = onnxWhere(condition, X, Y, numDimsCondition, numDimsX, numDimsY)
bigz = zeros(size(condition + X + Y));      % broadcast
condition = condition + bigz;
X = X + bigz;
output = Y + bigz;
output(condition==1) = X(condition==1);
numDimsOutput = max([numDimsCondition, numDimsX, numDimsY]);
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

function [dim1, dim2, numDimsY] = prepareFlattenArgs(X, ONNXAxis, numDimsX)
% Prepares arguments for implementing the ONNX Flatten operator

% ONNXAxis is the number of dimensions that go on the left in ONNX, so here
% it is the number of dimensions that go on the right.
if ONNXAxis < 0
    ONNXAxis = ONNXAxis + numDimsX;
end
if ONNXAxis == 0
    dim2 = 1;
else
    dim2 = prod(size(X, numDimsX+1-ONNXAxis:numDimsX));     % numel on the right
end
dim1 = numel(X)/dim2;                                   % numel on the left
numDimsY = 2;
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

function dims = prepareReduceArgs(ONNXAxes, numDimsX)
% Prepares arguments for implementing the ONNX Reduce operator
if isempty(ONNXAxes)
    ONNXAxes = 0:numDimsX-1;   % All axes
end
ONNXAxes(ONNXAxes<0) = ONNXAxes(ONNXAxes<0) + numDimsX;
dims = numDimsX - ONNXAxes;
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

function [S, numDimsY] = prepareSliceArgs(X, Starts, Ends, Axes, Steps, numDimsX)
% Prepares arguments for implementing the ONNX Slice operator

% Starts, Ends and Axes are all origin 0. Axes refer to the ONNX dimension
% ordering, but X uses the reverse, DLT ordering. Starts, Ends, Axes, and
% Steps correspond positionally. Axes and Steps may be omitted, with
% defaults described in the ONNX spec.

% Set default Axes and Steps if not supplied
if isempty(Axes)
    Axes = 0:numDimsX-1;   % All axes
end
Axes(Axes<0) = Axes(Axes<0) + numDimsX; % Handle negative Axes.
if isempty(Steps)
    Steps = ones(1, numel(Starts));
end
% Init all dims to :
S.subs = repmat({':'}, 1, numDimsX);
S.type = '()';
% Set Starts and Ends for each axis
for i = 1:numel(Axes)
    DLTDim = numDimsX - Axes(i);                                               % The DLT dim is the reverse of the ONNX dim.
    % "If a negative value is passed for any of the start or end indices,
    % it represents number of elements before the end of that dimension."
    if Starts(i) < 0
        Starts(i) = size(X,DLTDim) + Starts(i);
    end
    if Ends(i) < 0
        Ends(i) = max(-1, size(X,DLTDim) + Ends(i));                        % The -1 case is when we're slicing backward and want to include 0.
    end
    % "If the value passed to start or end is larger than the n (the number
    % of elements in this dimension), it represents n."
    if Starts(i) > size(X,DLTDim)
        Starts(i) = size(X,DLTDim);
    end
    if Ends(i) > size(X,DLTDim)
        Ends(i) = size(X,DLTDim);
    end
    if Steps(i) > 0
        S.subs{DLTDim} = 1 + (Starts(i) : Steps(i) : Ends(i)-1);            % 1 + (Origin 0 indexing with end index excluded)
    else
        S.subs{DLTDim} = 1 + (Starts(i) : Steps(i) : Ends(i)+1);            % 1 + (Origin 0 indexing with end index excluded)
    end
end
numDimsY = numDimsX;
end

function [sz, numDimsY] = prepareTileArgs(ONNXRepeats)
% Prepares arguments for implementing the ONNX Tile operator.  The
% generated code looks like this: 
% 
% [sz, NumDims.Y] = prepareTileArgs(Vars.repeats);
% Vars.Y = repmat(Vars.X, sz)

ONNXRepeats = extractdata(ONNXRepeats(:)');     % Make repeats a row.
if isscalar(ONNXRepeats)
    % If scalar, just repmat a 1D vector into a longer 1D vector
    sz = [ONNXRepeats 1];
else
    sz = fliplr(ONNXRepeats);
end
numDimsY = numel(ONNXRepeats);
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
