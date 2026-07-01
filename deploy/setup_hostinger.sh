#!/usr/bin/env bash
# ==============================================================================
# VibeVoice Studio - One-Click Setup Script for Hostinger VPS (Ubuntu / Debian)
# ==============================================================================
set -e

echo "🚀 Starting VibeVoice Studio deployment on Hostinger VPS..."

# 1. Update system & install essential tools
echo "📦 Checking system dependencies..."
sudo apt-get update
sudo apt-get install -y git curl ufw nginx certbot python3-certbot-nginx psmisc

# 2. Stop conflicting web servers (Apache2) & clear ports 80/443
echo "🧹 Stopping conflicting services (like Apache2) to free up port 80 & 443..."
sudo systemctl stop apache2 2>/dev/null || true
sudo systemctl disable apache2 2>/dev/null || true
sudo fuser -k 80/tcp 2>/dev/null || true
sudo fuser -k 443/tcp 2>/dev/null || true
sudo pkill -9 -f nginx 2>/dev/null || true

# 3. Start Nginx cleanly
echo "🌐 Starting Nginx service..."
sudo systemctl enable --now nginx || true
sudo systemctl start nginx || true

# 4. Install Docker & Docker Compose if not present
if ! command -v docker &> /dev/null; then
    echo "🐳 Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    rm get-docker.sh
else
    echo "✅ Docker is already installed."
fi

# 5. Configure UFW Firewall
echo "🛡️ Configuring Firewall..."
sudo ufw allow 22/tcp    # SSH
sudo ufw allow 80/tcp    # HTTP
sudo ufw allow 443/tcp   # HTTPS
sudo ufw --force enable || true

# 6. Prepare data directories
echo "📂 Creating data directories..."
mkdir -p ./data ./exports

# 7. Build and launch with Docker Compose
echo "🏗️ Building and starting VibeVoice Studio container..."
docker compose up -d --build

echo "=============================================================================="
echo "🎉 DEPLOYMENT SUCCESSFUL!"
echo "=============================================================================="
echo "Your app is now running locally on port 8000 inside Docker."
echo ""
echo "👉 NEXT STEPS FOR PRODUCTION DOMAIN & SSL (khmertts.pitouai.com):"
echo "1. Configure Nginx reverse proxy:"
echo "   sudo cp deploy/nginx.conf /etc/nginx/sites-available/vibevoice"
echo "   sudo ln -sf /etc/nginx/sites-available/vibevoice /etc/nginx/sites-enabled/"
echo "   sudo rm -f /etc/nginx/sites-enabled/default"
echo "2. Set your domain name in the config automatically:"
echo "   sudo sed -i 's/yourdomain.com www.yourdomain.com;/khmertts.pitouai.com www.khmertts.pitouai.com;/g' /etc/nginx/sites-available/vibevoice"
echo "3. Test Nginx and restart service:"
echo "   sudo nginx -t && sudo systemctl restart nginx"
echo "4. Enable free SSL via Let's Encrypt (ENTER YOUR EMAIL when prompted, do not press 'c'):"
echo "   sudo certbot --nginx -d khmertts.pitouai.com -d www.khmertts.pitouai.com"
echo "=============================================================================="
