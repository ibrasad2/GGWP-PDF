 % MATLAB code for GGWP PDF with multiple subplots
 

clear; clc; close all;

% Define the GGWP PDF function handle
% Parameters: (t, a, b, beta, theta)
ggwp_pdf = @(t, a, b, beta, theta) ...
    (a ./ (beta .* theta .* b)) .* ...
    (t ./ theta).^(1./beta - 1) .* ...
    (1 - ((t./theta).^(1./beta) ./ (1 + (t./theta).^(1./beta)))).^2 .* ...
    (((t./theta).^(1./beta) ./ (1 + (t./theta).^(1./beta)))).^(a - 1) .* ...
    exp(-(((t./theta).^(1./beta) ./ (1 + (t./theta).^(1./beta)))).^a ./ b) ./ ...
    (1 - exp(-1./b));

% x grid (positive support, avoid 0)
x = linspace(0.01, 3, 1000);

% ---------- Subplot 1: beta = 1.0, theta = 1.0, a = 0.8, b varies ----------
a1 = 0.8;
beta1 = [0.1, 0.5, 1.2, 0.5, 3.1]; 
theta1 = [0.4, 1.6, 0.8, 2.1, 0.3];
b_vals1 = [3.3, 2.1, 0.2, 0.3, 1.0];
colors1 = lines(length(b_vals1));

figure('Position', [100 100 1200 800]);

subplot(2,2,1);
hold on;
for i = 1:length(b_vals1)
    y = ggwp_pdf(x, a1, b_vals1(i), beta1(i), theta1(i));
    plot(x, y, 'LineWidth', 1.5, 'Color', colors1(i,:));
end
hold off;
xlabel('t', 'FontSize', 12);
ylabel('f(t)', 'FontSize', 12);
ylim([0 1]);
leg = legend(arrayfun(@(i) sprintf('a=%.1f, b=%.1f, \\beta=%.1f, \\theta=%.1f', ...
    a1, b_vals1(i), beta1(i), theta1(i)), 1:length(b_vals1), 'UniformOutput', false), ...
    'Location', 'best', 'FontSize', 9 );
set(leg, 'Box', 'off');
set(gca, 'FontSize', 11, 'Box', 'on');

% ---------- Subplot 2: beta = 1.0, theta = 1.0, b = 0.8, a varies ----------
b2 = 0.8;
beta2 =  [1.2, 0.8, 0.5, 0.3, 2.5];
theta2 = [0.5, 1.3, 2.0, 1.4, 1.2];
a_vals2 =[2.5, 3.5, 1.5, 0.5, 0.5];
colors2 = lines(length(a_vals2));

subplot(2,2,2);
hold on;
for i = 1:length(a_vals2)
    y = ggwp_pdf(x, a_vals2(i), b2, beta2(i), theta2(i));
    plot(x, y, 'LineWidth', 1.5, 'Color', colors2(i,:));
end
hold off;
xlabel('t', 'FontSize', 12);
ylabel('f(t)', 'FontSize', 12);
ylim([0 1]);
leg = legend(arrayfun(@(i) sprintf('a=%.1f, b=%.1f, \\beta=%.1f, \\theta=%.1f', ...
    a_vals2(i), b2, beta2(i), theta2(i)), 1:length(a_vals2), 'UniformOutput', false), ...
    'Location', 'best', 'FontSize', 9);
set(leg, 'Box', 'off');
set(gca, 'FontSize', 11, 'Box', 'on');

% ---------- Subplot 3: a = 1.0, b = 0.8, beta = 1.0, theta varies ----------
a3 = [0.8, 3.1, 0.5, 0.1, 2.3];
b3 =[2.3, 2.1, 1.6, 1.6, 4.1];
beta3 = 1.0;
theta_vals3 = [0.5, 1.0, 1.5, 2.0, 3.0];
colors3 = lines(length(theta_vals3));

subplot(2,2,3);
hold on;
for i = 1:length(theta_vals3)
    y = ggwp_pdf(x, a3(i), b3(i), beta3, theta_vals3(i));
    plot(x, y, 'LineWidth', 1.5, 'Color', colors3(i,:));
end
hold off;
xlabel('t', 'FontSize', 12);
ylabel('f(t)', 'FontSize', 12);
ylim([0 1]);
leg = legend(arrayfun(@(i) sprintf('a=%.1f, b=%.1f, \\beta=%.1f, \\theta=%.1f', ...
    a3(i), b3(i), beta3, theta_vals3(i)), 1:length(theta_vals3), 'UniformOutput', false), ...
    'Location', 'best', 'FontSize', 9);
set(leg, 'Box', 'off');
set(gca, 'FontSize', 11, 'Box', 'on');

% ---------- Subplot 4: beta = 1.0, theta = 1.0, b = 1.2, a varies ----------
b4 = [3.5, 2.6, 1.2, 0.70, 0.5];
beta4 =[0.3, 1.4, 0.7, 2.5, 0.1];
theta4 = 1.0;
a_vals4 = [0.3, 0.8, 1.5, 3.0, 5.0];
colors4 = lines(length(a_vals4));

subplot(2,2,4);
hold on;
for i = 1:length(a_vals4)
    y = ggwp_pdf(x, a_vals4(i), b4(i), beta4(i), theta4);
    plot(x, y, 'LineWidth', 1.5, 'Color', colors4(i,:));
end
hold off;
xlabel('t', 'FontSize', 12);
ylabel('f(t)', 'FontSize', 12);
ylim([0 3]);
leg = legend(arrayfun(@(i) sprintf('a=%.1f, b=%.1f, \\beta=%.1f, \\theta=%.1f', ...
    a_vals4(i), b4(i), beta4(i), theta4), 1:length(a_vals4), 'UniformOutput', false), ...
    'Location', 'best', 'FontSize', 9);
set(leg, 'Box', 'off');
set(gca, 'FontSize', 11, 'Box', 'on');

% Improve overall figure quality
set(gcf, 'Color', 'white');

% Optional: Save as high-resolution image
% print(gcf, 'GGWP_PDF_subplots.png', '-dpng', '-r300');