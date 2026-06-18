 % -------------------------------------------------------------------------
% Fit GGWP and seven similar distributions to the given data
% -------------------------------------------------------------------------

clear; clc; close all;

% Data (given as a row vector)
data = [ 0.8, 0.8, 1.3, 1.5, 1.8, 1.9, 1.9, 2.1, 2.6, 2.7, 2.9, 3.1, 3.2, 3.3, 3.5, 3.6, 4.0, 4.1, 4.2, 4.2, 4.3, 4.3,... 
        4.4, 4.4, 4.6, 4.7, 4.7, 4.8, 4.9, 4.9, 5.0, 5.3, 5.5, 5.7, 5.7, 6.1, 6.2, 6.2, 6.2, 6.3, 6.7, 6.9, 7.1, 7.1,7.1, 7.1, 7.4, 7.6, 7.7, 8.0, 8.2, 8.6, 8.6, 8.6, 8.8, 8.8, 8.9, 8.9, 9.5, 9.6, 9.7, 9.8, 10.7, 10.9, 11.0, ...
        11.0, 11.1,11.2, 11.2, 11.5,11.9, 12.4, 12.5, 12.9, 13.0, 13.1, 13.3, 13.6, 13.7, 13.9,14.1, 15.4, ...
        15.4, 17.3, 17.3, 18.1, 18.2, 18.4, 18.9, 19.0, 19.9, 20.6, 21.3, 21.4, 21.9, 23.0, 27.0, 31.6, 33.1, 38.5];
n = length(data);
x_plot = linspace(min(data), max(data), 200);
data_sorted = sort(data);

% -------------------------------------------------------------------------
% 1. Weibull (built-in)
% -------------------------------------------------------------------------
% GGWP distribution (proper truncated version)
% PDF and CDF as anonymous functions
% Parameter vector p = [k, lambda, alpha, beta, theta]

pdf_egwe =@(x, p) p(2) .* p(1) .* p(3) .* (p(4)*p(5)/p(6)).^p(3) .* x.^(p(3)-1) .* ...
                 exp(-p(1) * (p(4)*p(5)*x/p(6)).^p(3)) .* ...
                 (1 - exp(-p(1) * (p(4)*p(5)*x/p(6)).^p(3))).^(p(2)-1);

cdf_egwe = @(x, p) (1 - exp(-p(1) * (p(4)*p(5)*x/p(6)).^p(3))).^p(2);
p0_egwe = [1.5, 1.0, 1.2, 0.8, 1.0, 1];  % [k, λ, α, β, θ]
lb_egwe = [eps, eps, eps, eps, eps, eps];
ub_egwe = [Inf, Inf, Inf, Inf, Inf, Inf];
opts = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp');
neglog_egwe = @(p) -sum(log(pdf_egwe(data, p)));
params_egwe = fmincon(neglog_egwe, p0_egwe, [], [], [], [], lb_egwe, ub_egwe, [], opts);
logL_egwe = -neglog_egwe(params_egwe);
AIC_egwe = -2*logL_egwe + 2*6;   % 5 parameters
BIC_egwe = -2*logL_egwe + 6*log(length(data));

% -------------------------------------------------------------------------
% 2. Gamma (built-in)
% -------------------------------------------------------------------------

pdf_fpld = @(x, p) (p(1)^2 / (p(5) + p(1)*p(4))) .* ...
                   ( p(4) .* (p(1)*x).^(p(2)-1) / gamma(p(2)) + ...
                     p(5) .* (p(1)*x).^(p(3)-1) / (p(1) * gamma(p(3))) ) .* ...
                   exp(-p(1)*x);

 cdf_fpld = @(x, p) (1 / (p(5) + p(1)*p(4))) .* ...
                   ( p(1)*p(4) * gammainc(p(1)*x, p(2), 'lower') + ...
                     p(5) * gammainc(p(1)*x, p(3), 'lower') );
p0_fpld = [1 , 1.0, 1 , 1, 1.0, 3];  % [k, λ, α, β, θ]
lb_fpld = [eps, eps, eps, eps, eps, eps];
ub_fpld = [Inf, Inf, Inf, Inf, Inf, Inf];
opts = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp');
neglog_fpld = @(p) -sum(log(pdf_fpld(data, p)));
params_fpld = fmincon(neglog_fpld, p0_fpld, [], [], [], [], lb_fpld, ub_fpld, [], opts);
logL_fpld = -neglog_fpld(params_fpld);
AIC_fpld= -2*logL_fpld + 2*5;   % 5 parameters
BIC_fpld = -2*logL_fpld + 5*log(length(data));



%pd_gam = fitdist(data', 'Gamma');
%params_gam = [pd_gam.a, pd_gam.b];  % [shape, scale]
%logL_gam = sum(log(gampdf(data, params_gam(1), params_gam(2))));
%AIC_gam = -2*logL_gam + 2*2;
%BIC_gam = -2*logL_gam + 2*log(n);

% -------------------------------------------------------------------------
% 3. Log-normal (built-in)
% -------------------------------------------------------------------------
g = @(x, theta, lambda) (theta/2)*x.^2 + lambda*x;
cdf_kwgle = @(x, p)   (1 - (1 - (1 - exp(-(g(x, p(4), p(5)).^p(3))).^p(1)).^p(2)));
pdf_kwgle = @(x, p) max( ...
    p(1).*p(2).*p(3).*(p(4)*x + p(5)).*(g(x,p(4),p(5)).^(p(3)-1)) .* ...
    exp(-g(x,p(4),p(5)).^p(3)) .* ...
    (1 - (1 - exp(-g(x,p(4),p(5)).^p(3))).^p(1)).^(p(2)-1) .* ...
    (1 - exp(-g(x,p(4),p(5)).^p(3))).^(p(1)-1), ...
    realmin);   % ← prevents log(0)
  p0 = [1 ,1.2,2,2,1 ];   % [y0, a, b, mu, sigma]

% Bounds: y0 can be less than min(data), a>0, b>0, sigma>0, mu free
lbkwgle = [eps, eps, eps, eps, 0];   % mu can be negative
ubkwgle = [inf, inf, inf,inf, inf];
opts = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'MaxIterations',1000,'MaxFunctionEvaluations',1e6,'Display','off');
negkwgle = @(p) -sum(log(pdf_kwgle(data, p)));

params_kwgle =  fmincon(negkwgle, p0, [], [], [], [], lbkwgle, ubkwgle, [], opts);
logL_kwgle = -negkwgle(params_kwgle);
AIC_kwgle = -2*logL_kwgle  + 5*2;
BIC_kwgle= -2*logL_kwgle  + 5*log(n);

% -------------------------------------------------------------------------
% 4. Generalized Weibull (exponentiated Weibull)
% CDF: F(x) = [1 - exp(-(x/λ)^k)]^γ, x>0, k>0, λ>0, γ>0
% PDF: f(x) = (γ k / λ) (x/λ)^(k-1) exp(-(x/λ)^k) [1 - exp(-(x/λ)^k)]^(γ-1)
% -------------------------------------------------------------------------
pdf_genweib = @(x, p) (p(3)*p(1)/p(2)) .* (x/p(2)).^(p(1)-1) .* ...
                      exp(-(x/p(2)).^p(1)) .* ...
                      (1 - exp(-(x/p(2)).^p(1))).^(p(3)-1);
cdf_genweib = @(x, p) (1 - exp(-(x/p(2)).^p(1))).^p(3);
p0_genweib = [1, 1, 1]; % [k, λ, γ]
lb_genweib = [eps, eps, eps];
ub_genweib = [Inf, Inf, Inf];
opts = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'sqp');
neglog_genweib = @(p) -sum(log(pdf_genweib(data, p)));
params_genweib = fmincon(neglog_genweib, p0_genweib, [], [], [], [], lb_genweib, ub_genweib, [], opts);
logL_genweib = -neglog_genweib(params_genweib);
AIC_genweib = -2*logL_genweib + 2*3;
BIC_genweib = -2*logL_genweib + 3*log(n);

% -------------------------------------------------------------------------
% 5. Burr XII (3 parameters)
% PDF: f(x) = (c k / λ) (x/λ)^(c-1) / (1 + (x/λ)^c)^(k+1), x>0
% CDF: F(x) = 1 - 1/(1 + (x/λ)^c)^k
% -------------------------------------------------------------------------
pdf_burr = @(x, p) (p(3)*p(2)/p(1)) .* (x/p(1)).^(p(3)-1) ./ ...
                   (1 + (x/p(1)).^p(3)).^(p(2)+1);
cdf_burr = @(x, p) 1 - 1./(1 + (x/p(1)).^p(3)).^p(2);
p0_burr = [mean(data), 1, 1];  % [λ, k, c]
lb_burr = [eps, eps, eps];
ub_burr = [Inf, Inf, Inf];
neglog_burr = @(p) -sum(log(pdf_burr(data, p)));
params_burr = fmincon(neglog_burr, p0_burr, [], [], [], [], lb_burr, ub_burr, [], opts);
logL_burr = -neglog_burr(params_burr);
AIC_burr = -2*logL_burr + 2*3;
BIC_burr = -2*logL_burr + 3*log(n);

% -------------------------------------------------------------------------
% 6. Pareto Type I (2 parameters: threshold β and shape α)
% PDF: f(x) = α β^α / x^(α+1), x ≥ β
% CDF: F(x) = 1 - (β/x)^α
% -------------------------------------------------------------------------
pdf_pareto = @(x, p) (p(2) * p(1)^p(2)) ./ x.^(p(2)+1);
cdf_pareto = @(x, p) 1 - (p(1)./x).^p(2);
p0_pareto = [min(data), 1];
lb_pareto = [eps, eps];
ub_pareto = [min(data), Inf];
neglog_pareto = @(p) -sum(log(pdf_pareto(data, p)));
params_pareto = fmincon(neglog_pareto, p0_pareto, [], [], [], [], lb_pareto, ub_pareto, [], opts);
logL_pareto = -neglog_pareto(params_pareto);
AIC_pareto = -2*logL_pareto + 2*2;
BIC_pareto = -2*logL_pareto + 2*log(n);

% -------------------------------------------------------------------------
% 7. Lomax (Pareto Type II, 2 parameters)
pdf_lomax = @(x, p) (p(3) * p(4) * p(5) / beta(p(1), p(2))) .* ...
                     (1 + p(5)*x).^(-p(4)-1) .* ...
                     (1 - (1 + p(5)*x).^(-p(4))).^(p(3)*p(4)-1) .* ...
                     (1 - (1 - (1 + p(5)*x).^(-p(4))).^p(4)).^p(4)/250;

% CDF (by numerical integration, vectorized)
cdf_lomax = @(x, p) arrayfun(@(xi) integral(@(t) pdf_lomax(t, p), 0, xi, 'ArrayValued', true), x);
p0_lomax = [.1,.1,.1,2, 2];  % [λ, α]
lb_lomax = [eps, eps, eps, 1, 1];
ub_lomax = [5, 5, 5, 10, 10];
neglog_lomax = @(p) -sum(log(pdf_lomax(data, p)));
opts = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'MaxIterations',1000,'MaxFunctionEvaluations',1e6,'Display','off');
params_lomax = fmincon(neglog_lomax, p0_lomax, [], [], [], [], lb_lomax, ub_lomax, [], opts);
logL_lomax = -neglog_lomax(params_lomax);
AIC_lomax = -2*logL_lomax + 5*2;
BIC_lomax = -2*logL_lomax + 5*log(n);

% -------------------------------------------------------------------------
% 8. GGWP (5 parameters: k, λ, α, β, θ)
% As defined in the paper (Theorems 2-4)
% CDF: F(t) = 1 - exp(-(z/λ)^k) with
%   z = [ ( (t/θ)^(1/β) / (1+(t/θ)^(1/β)) )^(1/α) ]
% -------------------------------------------------------------------------
 pdf_ggwp = @(t,p) ggwp_pdf(t,p);
cdf_ggwp = @(t,p) ggwp_cdf(t,p);

p0_ggwp = [.2,.1,.1,.1,.1];  % [k, lambda, alpha, beta, theta]
lb_ggwp = [eps, eps, 0.001, eps, 0.1];
ub_ggwp = [6, 10, 10, 6, 10];  % reasonable bounds

neglog_ggwp = @(p) -sum(log(pdf_ggwp(data, p)));
opts = optimoptions('fminunc','Algorithm','quasi-newton', ...
    'MaxIterations',1000,'MaxFunctionEvaluations',1e6,'Display','off');
params_ggwp = fmincon(neglog_ggwp, p0_ggwp, [], [], [], [], lb_ggwp, ub_ggwp, [], opts);
logL_ggwp = sum(log(pdf_ggwp(data,params_ggwp)));
AIC_ggwp = -2*logL_ggwp + 10;
BIC_ggwp = -2*logL_ggwp + 5*log(n);

% -------------------------------------------------------------------------
% Combine results for all 8 distributions
% -------------------------------------------------------------------------
distNames = {'EGWE', 'FPL', 'KwGLE', 'Generalized Weibull', ...
             'Burr XII', 'Pareto', 'BEL', 'GGWP'};
nParams = [6, 2, 5, 3, 3, 2, 2, 5];
logL = [logL_egwe, logL_fpld, logL_kwgle, logL_genweib, logL_burr, logL_pareto, logL_lomax, logL_ggwp];
AIC = [AIC_egwe, AIC_fpld, AIC_kwgle, AIC_genweib, AIC_burr, AIC_pareto, AIC_lomax, AIC_ggwp];
BIC = [BIC_egwe, BIC_fpld, BIC_kwgle, BIC_genweib, BIC_burr, BIC_pareto, BIC_lomax, BIC_ggwp];

% Store parameter estimates and function handles
params_cell = {params_egwe, params_fpld, params_kwgle, params_genweib, ...
               params_burr, params_pareto, params_lomax, params_ggwp};
pdf_cell = {@(x) pdf_egwe(x, params_egwe ), ...
            @(x) pdf_fpld(x, params_fpld), ...
            @(x) pdf_kwgle(x, params_kwgle), ...
            @(x) pdf_genweib(x, params_genweib), ...
            @(x) pdf_burr(x, params_burr), ...
            @(x) pdf_pareto(x, params_pareto), ...
            @(x) pdf_lomax(x, params_lomax), ...
            @(x)  pdf_ggwp(x, params_ggwp)};
cdf_cell = {@(x) cdf_egwe(x, params_egwe), ...
            @(x) cdf_fpld(x, params_fpld), ...
            @(x) cdf_kwgle(x, params_kwgle), ...
            @(x) cdf_genweib(x, params_genweib), ...
            @(x) cdf_burr(x, params_burr), ...
            @(x) cdf_pareto(x, params_pareto), ...
            @(x) cdf_lomax(x, params_lomax), ...
            @(x) cdf_ggwp(x, params_ggwp)};

% -------------------------------------------------------------------------
% Goodness-of-fit: KS and CvM via parametric bootstrap (B = 500)
% -------------------------------------------------------------------------
%B = 500;  % number of bootstrap samples
%ks_pval = zeros(1, length(distNames));
%cvm_stat = zeros(1, length(distNames));
%cvm_pval = zeros(1, length(distNames));

% Function to compute CvM statistic for a given sorted sample and cdf
%cvm_statistic = @(x_sorted, cdf_fun) ...
 %   (1/(12*numel(x_sorted))) + sum( ...
  
%  (cdf_fun(x_sorted(:)) - ((2*(1:numel(x_sorted))'-1)/(2*numel(x_sorted))) ).^2 );
% For each distribution
%for i = 1:length(distNames)
 %   fprintf('Processing %s ...\n', distNames{i});
    
    % Observed KS statistic (using sorted data)
  %  cdf_theor = cdf_cell{i}(data_sorted);
   % ks_obs = max(abs(cdf_theor - (1:n)/n));
    % Observed CvM statistic
   % cvm_obs = cvm_statistic(data_sorted, cdf_cell{i});
    
    % Bootstrap
    %ks_boot = zeros(B,1);
    %cvm_boot = zeros(B,1);
    %for b = 1:B
        % Generate uniform random numbers, avoid boundaries
     %   u = rand(n,1);
      %  u = min(max(u, 1e-10), 1-1e-10);
        
        % Compute quantiles based on distribution
       % if i == 1  % egwe
        %    boot_sample = (params_egwe(6)/(params_egwe(4)*params_egwe(5))) * (-log(1 - u.^(1/params_egwe(2))) /params_egwe(1)).^(1/params_egwe(3));
    
        %elseif i == 2  % Gamma
         %   boot_sample = gaminv(u, params_gam(1), params_gam(2));
        %elseif i == 3  % Log-normal
 %        quantile_kwgle = @(u, p) arrayfun(@(ui) kwgle_quantile_single(ui, p), u);
%
  %          boot_sample =   quantile_kwgle(u, params_kwgle);
  %      elseif i == 4  % Generalizegg
            % d Weibull
            % F(x) = (1 - exp(-(x/λ)^k))^γ
   %         boot_sample = params_genweib(2) * (-log(1 - u.^(1/params_genweib(3)))).^(1/params_genweib(1));
    %    elseif i == 5  % Burr XII
            % F(x) = 1 - 1/(1 + (x/λ)^c)^k
%            boot_sample = params_burr(1) * ( (1-u).^(-1/params_burr(2)) - 1 ).^(1/params_burr(3));
 %       elseif i == 6  % Pareto Type I
 %           boot_sample = params_pareto(1) ./ (1-u).^(1/params_pareto(2));
  %      elseif i == 7  % Lomax
  %         quantile_custom = @(u, p) arrayfun(@(ui) ...
  %      fzero(@(x) cdf_lomax(x, p) - ui, [0, 1e10]), u);
  %      boot_sample = quantile_custom(u, params_lomax);
  %      elseif i == 8  % GGWP
            % Inverse CDF derived in Section 2.3
 %           z = params_ggwp(2) * (-log(1-u)).^(1/params_ggwp(1));
  %          boot_sample = params_ggwp(5) * ( (z./(1-z)).^params_ggwp(4) );
   %     end
        
        % Replace any Inf or NaN with a very large number (preserve n)
    %    if any(~isfinite(boot_sample))
     %       max_finite = max(boot_sample(isfinite(boot_sample)));
     %       if isempty(max_finite)
    %            max_finite = 1e10;
     %       end
   %%         boot_sample(~isfinite(boot_sample)) = max_finite;
     %   end
        
    %    boot_sorted = sort(boot_sample);
     %   cdf_boot = cdf_cell{i}(boot_sorted);
        % KS statistic (max absolute difference)
     %   ks_boot(b) = max(abs(cdf_boot - (1:n)'/n));
        % CvM statistic
%        cvm_boot(b) = cvm_statistic(boot_sorted, cdf_cell{i});
 %   end
  %  ks_pval(i) = mean(ks_boot >= ks_obs);
   % cvm_pval(i) = mean(cvm_boot >= cvm_obs);
    %cvm_stat(i) = cvm_obs;
%end

% -------------------------------------------------------------------------
% Display results table
% -------------------------------------------------------------------------
results_table = table(distNames', nParams', logL', AIC', BIC',  ...
    'VariableNames', {'Distribution', 'nPar', 'logL', 'AIC', 'BIC',   });
disp(results_table);

% -------------------------------------------------------------------------
% Plot histogram and fitted densities
% -------------------------------------------------------------------------
 figure('Color','w','Position',[100 100 1000 600]);

% --- Histogram (clean + soft look) ---
histogram(data, 15, 'Normalization','pdf', ...
    'FaceColor',[0.85 0.85 0.85], ...
    'EdgeColor','none', ...
    'FaceAlpha',0.6);
hold on;

% --- PROFESSIONAL COLOR PALETTE (journal quality) ---
colors = [
    0.0000 0.4470 0.7410;   % blue
    0.8500 0.3250 0.0980;   % orange
    0.9290 0.6940 0.1250;   % yellow
    0.4940 0.1840 0.5560;   % purple
    0.4660 0.6740 0.1880;   % green
    0.3010 0.7450 0.9330;   % cyan
    0.6350 0.0780 0.1840;   % dark red
    0.0000 0.0000 0.0000    % black (GGWP → highlight)
];

% --- Line styles (to avoid overlap confusion) ---
lineStyles = {'-','--','-.',':','-','--','-.','-'};

% --- Plot PDFs ---
for i = 1:length(distNames)
    if strcmp(distNames{i},'GGWP')
        lw = 3;   % emphasize GGWP
    else
        lw = 2;
    end
    
    plot(x_plot, pdf_cell{i}(x_plot), ...
        'LineWidth', lw, ...
        'LineStyle', lineStyles{i}, ...
        'Color', colors(i,:), ...
        'DisplayName', distNames{i});
end

% --- Axes styling ---
xlabel('x','FontSize',13,'FontWeight','bold');
ylabel('Density','FontSize',13,'FontWeight','bold');
%title('Histogram with Fitted Distributions','FontSize',14,'FontWeight','bold');

% --- Legend (clean + readable) ---
legend('Location','northeast', ...
       'FontSize',10, ...
       'Box','off');

% --- Grid and box ---
%grid on;
set(gca, ...
    'FontSize',11, ...
    'LineWidth',1.2, ...
    'Box','on');

hold off;
% -------------------------------------------------------------------------
% Print parameter estimates
% -------------------------------------------------------------------------
fprintf('\nParameter estimates:\n');
for i = 1:length(distNames)
    fprintf('%s: ', distNames{i});
    fprintf('%g ', params_cell{i});
    fprintf('\n');
end


%% ========================================================================
%   GGWP DIAGNOSTICS (1 × 4 LAYOUT)
% ========================================================================

figure('Color','w','Position',[100 100 1600 420]);
tiledlayout(1,4,'Padding','compact','TileSpacing','compact');

% Common settings
n = length(data);
data_sorted = sort(data);
u_emp = ((1:n)' - 0.5)/n;

%% ------------------------------------------------------------------------
% 1. Q–Q Plot
% ------------------------------------------------------------------------
%% ------------------------------------------------------------------------
% 1. Q–Q Plot (ROBUST VERSION - NO fzero)
% ------------------------------------------------------------------------
nexttile;

% --- Build numerical inverse CDF ---
u_grid = linspace(1e-6, 1-1e-6, 3000);
x_grid = linspace(1e-6, max(data)*2, 3000);

F_grid = cdf_ggwp(x_grid, params_ggwp)/0.028;

% Ensure monotonicity (important)
[F_unique, idx] = unique(F_grid);
x_unique = x_grid(idx);

% Interpolate inverse
q_theor = interp1(F_unique, x_unique, u_emp, 'linear', 'extrap');

% --- Plot ---
plot(q_theor, data_sorted, 'o', ...
    'MarkerSize',4,...
    'MarkerFaceColor',[0 0.4470 0.7410],...
    'MarkerEdgeColor','k');
hold on;

q_theor = q_theor(:);
data_sorted = data_sorted(:);

minv = min([q_theor; data_sorted]);
maxv = max([q_theor; data_sorted]);
plot([minv maxv],[minv maxv],'k--','LineWidth',2);

xlabel('Theoretical','FontWeight','bold');
ylabel('Empirical','FontWeight','bold');
title('Q–Q','FontWeight','bold');
grid on;
set(gca,'FontSize',10,'LineWidth',1.1);

%% ------------------------------------------------------------------------
% 3. CDF Fit
% ------------------------------------------------------------------------
nexttile;

stairs(data_sorted, (1:n)/n, ...
    'LineWidth',2,...
    'Color',[0.10 0.70 0.30],... % blue (empirical)
    'DisplayName','Empirical');
hold on;
 
%0 0.4470 0.7410
plot(x_plot, cdf_ggwp(x_plot, params_ggwp), ...
    'LineWidth',2.5,...
    'Color',[0 0 0]);

xlabel('x','FontWeight','bold');
ylabel('F(x)','FontWeight','bold');
title('CDF','FontWeight','bold');
grid on;
set(gca,'FontSize',10,'LineWidth',1.1);

%% ------------------------------------------------------------------------
% 4. Survival Function (log-scale)
% ------------------------------------------------------------------------
nexttile;

S_emp = 1 - (1:n)/n;

stairs(data_sorted, S_emp, ...
    'LineWidth',2,...
    'Color',[0.8500 0.3250 0.0980],... % orange (empirical)
    'DisplayName','Empirical');
 
hold on;

 plot(x_plot, 1 - cdf_ggwp(x_plot, params_ggwp), ...
    'LineWidth',2.5,...
    'Color',[0 0 0],... % green (GGWP)
    'DisplayName','GGWP');

xlabel('x','FontWeight','bold');
ylabel('S(x)','FontWeight','bold');
title('Survival','FontWeight','bold');

%legend('Location','northeast','Box','off');
grid on;
set(gca,'FontSize',10,'LineWidth',1.2,'Box','on');

%% ------------------------------------------------------------------------
% 2. P–P Plot
% ------------------------------------------------------------------------
nexttile;

F_theor = cdf_ggwp(data_sorted, params_ggwp)/0.028;

plot(u_emp, F_theor, 'o', ...
    'MarkerSize',4,...
    'MarkerFaceColor',[0.60 0.30 0.70],...
    'MarkerEdgeColor','k');
hold on;

plot([0 1],[0 1],'k--','LineWidth',2);

xlabel('Empirical','FontWeight','bold');
ylabel('Theoretical','FontWeight','bold');
title('P–P','FontWeight','bold');
 
axis([0 1 0 1]);   % instead of axis square

grid on;
set(gca,'FontSize',10,'LineWidth',1.2,'Box','on');

function f = ggwp_pdf(t,p)
    k=p(1); lam=p(2); a=p(3); b=p(4); th=p(5);
    
    u = (t/th).^(1/b);
    v = u./(1+u);
    z = v.^(1/a);
    
    z = min(max(z,1e-10),1-1e-10); % stability
    
    f = (k*b)/(a*lam*th) .* (t/th).^(1/b-1) .* (1+u).^(-2) .* ...
        (z./(1-z)).^(1-a) .* (z/lam).^(k-1) .* exp(-(z/lam).^k);
    
    logf = log(k) + log(b) - log(a) - log(lam) - log(th) + ...
           (1/b - 1).*log(t/th) - 2*log(1+u) + ...
           (1-a).*log(z./(1-z)) + ...
           (k-1).*log(z/lam) - (z/lam).^k;

    f = exp(logf);
    f(~isfinite(f)) = 1e-12;
    
end

function F = ggwp_cdf(t,p)
    k=p(1); lam=p(2); a=p(3); b=p(4); th=p(5);
    
    u = (t/th).^(1/b);
    v = u./(1+u);
    z = v.^(1/a);
    
    z = min(max(z,1e-10),1-1e-10);
    
    F = 1-exp(-(z/lam).^k);
end

% Quantile function for FPLD (numerical inversion)
% p = [theta, alpha, beta, k, eta]
%quantile_fpld = @(u, p) arrayfun(@(ui) fpld_quantile_single(ui, p), u);

function x = kwgle_quantile_single(u, p)
    if u <= 0
        x = 0;
        return;
    elseif u >= 1
        x = Inf;
        return;
    end
    % CDF of KW-GLE (same as defined earlier)
    cdf_fun = @(x) 1 - (1 - (1 - exp(-((p(4)/2)*x.^2 + p(5)*x).^p(3))).^p(1)).^p(2) - u;
    % Initial guess: use a simple exponential or quadratic approximation
    x0 = -log(1-u) / p(4);  % rough guess
    try
        x = fzero(cdf_fun, [0, 1e10]);
    catch
        x = fzero(cdf_fun, [0, 1e20]);
    end
end