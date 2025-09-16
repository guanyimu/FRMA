function env = parfor_env()
	addpath("/home/xiangbei/fusion/nuclear/meq")
    addpath("/home/xiangbei/fusion/nuclear/meq/RL_ENV")
    addpath("/home/xiangbei/fusion/nuclear/meq/private_")

    par_ing = 8;
    p = parpool(par_ing);
    cleanup = onCleanup(@() delete(p));  % 确保 pool 在结束时关闭

    envs = cell(1, par_ing);

    for i = 1:par_ing
        envs{i} = my_fusion_environment();
    end
    
    times = zeros(1, 10);
    for k = 1:10
        timeElapsed = tic;  % 记录开始时间
        parfor i = 1:par_ing
            env = envs{i};
            for j = 1:100
                if ~env.H.dobreak
                    env = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]');
                    % state = env.get_state();
                end
            end
            % envs{i} = env;  % 更新环境
        end
        times(k) = toc(timeElapsed);  % 记录当前循环的时间
    end

    % 打印 times 数组
    disp('Times for each iteration:');
    disp(times);
end
